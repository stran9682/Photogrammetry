using PhotogrammetryLibrary;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace Photogrammetry;

public static class Sift
{
	private const double DefaultSigma = 1.6;
	private const int DefaultIntervalSize = 3;

	/// <summary>
	///     Run the SIFT algorithm and generate features
	/// </summary>
	/// <param name="image"></param>
	/// <returns>A list of descriptors and their coordinates</returns>
	public static List<Feature> CreateFeatures(Image<L16> image)
	{
		// Produce base image by doubling the size of the input image
		// this creates keypoints which would've otherwise been lost
		// starting with the original image then immediately applying a blur.
		// Initial assumed blur of 0.5 doubles to 1 after upscale
		var sigmaDiff = (float)Math.Sqrt(Math.Pow(DefaultSigma, 2) - 1);

		image = image.Clone();
		image.Mutate(ctx => ctx
			.Resize(ctx.GetCurrentSize().Width * 2, ctx.GetCurrentSize().Height * 2, KnownResamplers.Triangle)
			.GaussianBlur(sigmaDiff));

		var octaves = (int)(Math.Log(Math.Min(image.Width, image.Height)) / Math.Log(2) - 2);
		List<Feature> features = [];

		for (var i = 0; i < octaves; i++)
		{
			var scaleSpace = CreateScaleSpace(image);

			var diffOfGaussians = CreateDoGOctave(scaleSpace);

			var potentialKeypoints = DetectLocalExtrema(diffOfGaussians);

			var keypoints = LocalizeAndOrientKeypoints(potentialKeypoints, diffOfGaussians, scaleSpace);

			features.AddRange(CreateDescriptors(keypoints, scaleSpace, i));

			var nextBase = i + 1 < octaves ? Utils.DownsampleByTwo(scaleSpace[^3]) : null;

			foreach (var layerImage in scaleSpace)
				layerImage.Dispose();

			if (nextBase != null)
				image = nextBase;
		}

		return features;
	}


	/// <summary>
	///     From an initial image, create a scale space over one octave (doubling of 𝛔).
	///     Each image is blurred by a factor of K=2<sup>1/S</sup>
	/// </summary>
	/// <param name="initialImage">The base image, or bottom of the octave. Will be referenced in the returned list</param>
	/// <param name="s">Number of intervals in the octave, defaults to 3</param>
	/// <param name="sigma">Strength of initial blur applied, defaults to 1.6</param>
	/// <returns><paramref name="s" />+3 blurred images in the scale space of the image. </returns>
	public static List<Image<L16>> CreateScaleSpace(Image<L16> initialImage, int s = DefaultIntervalSize,
		double sigma = DefaultSigma)
	{
		List<Image<L16>> scaleSpace = [initialImage];
		var k = Math.Pow(2, 1.0 / s);

		for (var i = 1; i < s + 3; i++)
		{
			var prevSigma = Math.Pow(k, i - 1) * sigma;
			var nextSigma = k * prevSigma;
			var diff = (float)Math.Sqrt(Math.Pow(nextSigma, 2) - Math.Pow(prevSigma, 2));

			var prevImage = scaleSpace[i - 1];
			scaleSpace.Add(prevImage.Clone(ctx => ctx.GaussianBlur(diff)));
		}

		return scaleSpace;
	}

	public static List<float[,]> CreateDoGOctave(List<Image<L16>> scaleSpace)
	{
		var diffOfGaussians = new List<float[,]>();
		for (var i = 1; i < scaleSpace.Count; i++)
		{
			var prevImage = scaleSpace[i - 1];
			var currentImage = scaleSpace[i];
			var dog = new float[currentImage.Height, currentImage.Width];

			currentImage.ProcessPixelRows(prevImage, (currentAccessor, prevAccessor) =>
			{
				for (var row = 0; row < prevAccessor.Height; row++)
				{
					var prevRow = prevAccessor.GetRowSpan(row);
					var currentRow = currentAccessor.GetRowSpan(row);

					for (var col = 0; col < prevRow.Length; col++)
						dog[row, col] = currentRow[col].PackedValue - prevRow[col].PackedValue;
				}
			});

			diffOfGaussians.Add(dog);
		}

		return diffOfGaussians;
	}

	/// <summary>
	///     Search for local scale space extrema.
	///     Potential features will either be smaller or larger than all 26 surrounding neighbors.
	/// </summary>
	/// <param name="dogOctave">An octave of Difference of Gaussian Images (DoG)</param>
	/// <returns>Locations of potential keypoints</returns>
	public static List<ImageCoordinate> DetectLocalExtrema(List<float[,]> dogOctave)
	{
		var result = new List<ImageCoordinate>();

		for (var layer = 1; layer < dogOctave.Count - 1; layer++)
		{
			var currentImage = dogOctave[layer];

			for (var row = 1; row < currentImage.GetLength(0) - 1; row++)
			for (var col = 1; col < currentImage.GetLength(1) - 1; col++)
				if (IsExtrema(dogOctave, row, col, layer))
					result.Add(new ImageCoordinate(layer, row, col));
		}

		return result;
	}

	private static bool IsExtrema(List<float[,]> dogOctave, int row, int col, int layer)
	{
		var center = dogOctave[layer][row, col];
		bool isMax = true, isMin = true;

		for (var dl = -1; dl <= 1; dl++)
		{
			var image = dogOctave[layer + dl];

			for (var dr = -1; dr <= 1; dr++)
			for (var dc = -1; dc <= 1; dc++)
			{
				if (dl == 0 && dr == 0 && dc == 0) continue;

				var val = image[row + dr, col + dc];
				if (val >= center) isMax = false;
				if (val <= center) isMin = false;

				if (!isMax && !isMin) return false;
			}
		}

		return isMax || isMin;
	}

	/// <summary>
	///     Localizes then calculates the orientation of a keypoint
	/// </summary>
	/// <param name="extremaCoordinates">Location of potential keypoints</param>
	/// <param name="dogOctave">An octave of Difference of Gaussian Images (DoG)</param>
	/// <param name="gaussians"></param>
	/// <returns>List of stable oriented keypoints</returns>
	public static List<Keypoint> LocalizeAndOrientKeypoints(
		List<ImageCoordinate> extremaCoordinates,
		List<float[,]> dogOctave,
		List<Image<L16>> gaussians
	)
	{
		List<Keypoint> keypoints = [];

		foreach (var localizedCoordinate in extremaCoordinates
			         .Select(coordinate => LocalizeExtremum(dogOctave, coordinate)).OfType<LocalizedImageCoordinate>()
			         .ToList())
		{
			var k = (int)Math.Round(localizedCoordinate.Layer);
			keypoints.AddRange(AssignOrientation(localizedCoordinate, gaussians[k]));
		}


		return keypoints;
	}

	/// <summary>
	///     Localizes a potential keypoint by fitting to the nearby data in scale and location,
	///     then using that information to determine if a point should be rejected
	///     for low contrast or poor edge localization.
	/// </summary>
	/// <param name="dogOctave">An octave of Difference of Gaussian Images (DoG)</param>
	/// <param name="coordinate">Location of the potential keypoint</param>
	/// <param name="r"></param>
	/// <returns>The localized keypoint, null if the keypoint isn't stable</returns>
	private static LocalizedImageCoordinate? LocalizeExtremum(List<float[,]> dogOctave, ImageCoordinate coordinate,
		int r = 10)
	{
		var coordinateWithOffset = coordinate;
		double[] gradient = null!;
		double[,] hessian = null!;
		double[]? offset = null!;
		var converged = false;

		for (var attempt = 0; attempt < 5; attempt++)
		{
			if (!Utils.IsWithinBounds(dogOctave, coordinateWithOffset)) return null;

			hessian = Utils.ApproximateHessian(dogOctave, coordinateWithOffset);
			gradient = Utils.ApproximateGradient(dogOctave, coordinateWithOffset);
			offset = Utils.CalculateOffset(hessian, gradient);

			if (offset == null) return null;

			// If offset is <= 0.5 in all dimensions, extremum lies within this sample pixel cube
			if (Math.Abs(offset[0]) <= 0.5 && Math.Abs(offset[1]) <= 0.5 && Math.Abs(offset[2]) <= 0.5)
			{
				converged = true;
				break;
			}

			coordinateWithOffset = new ImageCoordinate(
				coordinateWithOffset.Layer + (int)Math.Round(offset[2]),
				coordinateWithOffset.Row + (int)Math.Round(offset[1]),
				coordinateWithOffset.Column + (int)Math.Round(offset[0])
			);
		}

		if (!converged) return null;

		var row = coordinateWithOffset.Row;
		var col = coordinateWithOffset.Column;
		var layer = coordinateWithOffset.Layer;

		// remove low contrast points
		var contrast = dogOctave[layer][row, col] * Utils.ImageScale + 0.5 * (
			gradient[0] * offset[0] +
			gradient[1] * offset[1] +
			gradient[2] * offset[2]);

		if (Math.Abs(contrast) < 0.03) return null;

		// Eliminating edge responses
		var detH = hessian[0, 0] * hessian[1, 1] - Math.Pow(hessian[0, 1], 2);

		if (detH <= 0) return null;

		var traceH = hessian[0, 0] + hessian[1, 1];

		if (Math.Pow(traceH, 2) / detH > Math.Pow(r + 1, 2) / r) return null;

		return new LocalizedImageCoordinate(
			coordinateWithOffset.Column + offset[0],
			coordinateWithOffset.Row + offset[1],
			coordinateWithOffset.Layer + offset[2]
		);
	}

	/// <summary>
	///     Calculates the orientation of a keypoint to achieve image rotation invariance
	/// </summary>
	/// <param name="coordinate">Location of the potential keypoint stored as (row, col, layer)</param>
	/// <param name="gaussianImage">The gaussian blurred image with the same scale as the keypoint</param>
	/// <param name="s">Number of intervals </param>
	/// <param name="sigma"></param>
	/// <returns>Keypoints with orientation</returns>
	public static List<Keypoint> AssignOrientation(
		LocalizedImageCoordinate coordinate,
		Image<L16> gaussianImage,
		int s = DefaultIntervalSize,
		double sigma = DefaultSigma
	)
	{
		// since layer is just the power that k is raised to, need to calculate scale
		var k = Math.Pow(2, 1.0 / s);
		var scale = 1.5 * Math.Pow(k, coordinate.Layer) * sigma;
		var radius = (int)Math.Round(3 * scale); // 3 𝛔 away, anything further is close to 0

		const int bins = 36;
		var histogram = new double[bins];
		List<Keypoint> keypoints = [];

		for (var dr = -radius; dr <= radius; dr++)
		{
			var row = (int)Math.Round(coordinate.Row) + dr;

			if (row < 1 || row >= gaussianImage.Height - 1) continue;

			for (var dc = -radius; dc <= radius; dc++)
			{
				var col = (int)Math.Round(coordinate.Column) + dc;

				if (col < 1 || col >= gaussianImage.Width - 1) continue;

				var dx = gaussianImage[col + 1, row].PackedValue - gaussianImage[col - 1, row].PackedValue;
				var dy = gaussianImage[col, row + 1].PackedValue - gaussianImage[col, row - 1].PackedValue;
				var magnitude = Math.Sqrt(dx * dx + dy * dy);

				var orientation = Math.Atan2(dy, dx) * (180.0 / Math.PI);
				if (orientation < 0) orientation += 360.0;

				// gaussian weight centered on the keypoint
				var weight = Math.Exp(-(dr * dr + dc * dc) / (2.0 * Math.Pow(scale, 2))) /
				             (2.0 * Math.PI * Math.Pow(scale, 2));

				var histogramIndex = (int)Math.Round(orientation * bins / 360.0) % bins;
				if (histogramIndex < 0) histogramIndex += bins;
				histogram[histogramIndex] += weight * magnitude;
			}
		}

		// TODO: Review this
		// Smooth orientation histogram (6 passes of circular 3-tap box filter per Lowe 2004)
		var smoothed = new double[bins];
		for (var pass = 0; pass < 6; pass++)
		{
			for (var i = 0; i < bins; i++)
			{
				var l = i == 0 ? bins - 1 : i - 1;
				var r = (i + 1) % bins;
				smoothed[i] = (histogram[l] + histogram[i] + histogram[r]) / 3.0;
			}

			Array.Copy(smoothed, histogram, bins);
		}

		var orientationMax = histogram.Max();
		if (orientationMax <= 0)
		{
			keypoints.Add(new Keypoint(coordinate.Column, coordinate.Row, coordinate.Layer, 0));
			return keypoints;
		}

		// TODO: Review this
		for (var i = 0; i < bins; i++)
		{
			var l = i == 0 ? bins - 1 : i - 1;
			var r = (i + 1) % bins;

			if (
				!(histogram[i] > histogram[l]) ||
				!(histogram[i] > histogram[r]) ||
				!(histogram[i] >= 0.8 * orientationMax)
			)
				continue;

			var peakBinIndex = 0.5 * (histogram[l] - histogram[r]) /
			                   (histogram[l] - 2.0 * histogram[i] + histogram[r]);
			peakBinIndex = i + peakBinIndex;
			peakBinIndex =
				peakBinIndex < 0 ? bins + peakBinIndex :
				peakBinIndex >= bins ? peakBinIndex - bins : peakBinIndex;

			var orientation = 360.0 - peakBinIndex * 360.0 / bins;

			keypoints.Add(new Keypoint(coordinate.Column, coordinate.Row, coordinate.Layer, orientation));
		}

		return keypoints;
	}

	public static List<Feature> CreateDescriptors(
		List<Keypoint> keypoints,
		List<Image<L16>> gaussians,
		int octave,
		int s = DefaultIntervalSize,
		double sigma = DefaultSigma
	)
	{
		var descriptors = new List<Feature>(keypoints.Count);
		descriptors.AddRange(keypoints.Select(keypoint =>
			CreateDescriptor(keypoint, gaussians[(int)Math.Round(keypoint.Layer)], octave, s, sigma)));
		return descriptors;
	}

	private static Feature CreateDescriptor(
		Keypoint keypoint,
		Image<L16> gaussianImage,
		int octave,
		int s = DefaultIntervalSize,
		double sigma = DefaultSigma
	)
	{
		const int descriptorWidth = 4;
		const int bins = 8;
		const double maxBinRatio = 0.2;

		// 𝛔 = one half the width of the descriptor window (in subregion units)
		const double gaussianStrength = 0.5 * descriptorWidth;

		var scale = Math.Pow(2, keypoint.Layer / s) * sigma;
		var histWidth = 3.0 * scale;
		var radius = (int)Math.Round(histWidth * Math.Sqrt(2) * (descriptorWidth + 1) / 2.0 + 0.5);

		var histogram = new double[descriptorWidth, descriptorWidth, bins];
		var angleRad = keypoint.Orientation * (Math.PI / 180.0);
		var (sin, cos) = Math.SinCos(angleRad);

		for (var dr = -radius; dr <= radius; dr++)
		{
			var row = (int)Math.Round(keypoint.Row) + dr;
			if (row < 1 || row >= gaussianImage.Height - 1) continue;

			for (var dc = -radius; dc <= radius; dc++)
			{
				var col = (int)Math.Round(keypoint.Column) + dc;
				if (col < 1 || col >= gaussianImage.Width - 1) continue;

				// Rotate (dc, dr) into keypoint-aligned frame (Keypoint.Orientation is Cartesian CCW)
				var cRot = (dc * cos - dr * sin) / histWidth;
				var rRot = (dc * sin + dr * cos) / histWidth;

				var cBin = cRot + descriptorWidth / 2.0 - 0.5;
				var rBin = rRot + descriptorWidth / 2.0 - 0.5;

				if (rBin <= -1.0 || rBin >= descriptorWidth || cBin <= -1.0 || cBin >= descriptorWidth) continue;

				var weight = Math.Exp(-(cRot * cRot + rRot * rRot) / (2.0 * gaussianStrength * gaussianStrength));

				var dx = gaussianImage[col + 1, row].PackedValue - gaussianImage[col - 1, row].PackedValue;
				var dy = gaussianImage[col, row + 1].PackedValue - gaussianImage[col, row - 1].PackedValue;
				var weightedMagnitude = Math.Sqrt(dx * dx + dy * dy) * weight;

				var relOrientation = Math.Atan2(-dy, dx) * (180.0 / Math.PI) - keypoint.Orientation;
				relOrientation = (relOrientation % 360.0 + 360.0) % 360.0;
				var oBin = relOrientation * bins / 360.0;

				// TODO: Review this
				var r0 = (int)Math.Floor(rBin);
				var c0 = (int)Math.Floor(cBin);
				var o0 = (int)Math.Floor(oBin);

				var drFrac = rBin - r0;
				var dcFrac = cBin - c0;
				var doFrac = oBin - o0;

				for (var ri = 0; ri <= 1; ri++)
				{
					var rIdx = r0 + ri;
					if (rIdx is < 0 or >= descriptorWidth) continue;
					var wr = ri == 0 ? 1.0 - drFrac : drFrac;

					for (var ci = 0; ci <= 1; ci++)
					{
						var cIdx = c0 + ci;
						if (cIdx is < 0 or >= descriptorWidth) continue;
						var wc = ci == 0 ? 1.0 - dcFrac : dcFrac;

						for (var oi = 0; oi <= 1; oi++)
						{
							var oIdx = ((o0 + oi) % bins + bins) % bins;
							var wo = oi == 0 ? 1.0 - doFrac : doFrac;

							histogram[rIdx, cIdx, oIdx] += weightedMagnitude * wr * wc * wo;
						}
					}
				}
			}
		}

		// TODO: Review this
		var descriptor = new double[descriptorWidth * descriptorWidth * bins];
		var idx = 0;
		for (var r = 0; r < descriptorWidth; r++)
		for (var c = 0; c < descriptorWidth; c++)
		for (var o = 0; o < bins; o++)
			descriptor[idx++] = histogram[r, c, o];

		Utils.NormalizeDescriptor(descriptor);
		for (var i = 0; i < descriptor.Length; i++)
			if (descriptor[i] > maxBinRatio)
				descriptor[i] = maxBinRatio;
		Utils.NormalizeDescriptor(descriptor);

		var globalFactor = Math.Pow(2, octave - 1);
		return new Feature(
			keypoint.Column * globalFactor,
			keypoint.Row * globalFactor,
			scale * globalFactor,
			descriptor
		);
	}
}