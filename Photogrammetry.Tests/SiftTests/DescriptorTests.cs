using PhotogrammetryLibrary;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;

namespace Photogrammetry.Tests.SiftTests;

public class DescriptorTests
{
	private static Image<L16> CreateGaussianBlobPatch(int size, double scale, double offsetX, double offsetY,
		double contrast = 1.0)
	{
		var image = new Image<L16>(size, size);
		var cx = size / 2.0;
		var cy = size / 2.0;

		image.ProcessPixelRows(accessor =>
		{
			for (var r = 0; r < accessor.Height; r++)
			{
				var row = accessor.GetRowSpan(r);
				for (var c = 0; c < row.Length; c++)
				{
					var dx1 = c - (cx + offsetX);
					var dy1 = r - (cy + offsetY);
					var dx2 = c - (cx - offsetX * 0.5 + offsetY * 0.5);
					var dy2 = r - (cy - offsetY * 0.5 - offsetX * 0.5);

					var val = 128.0 + contrast * (
						80.0 * Math.Exp(-(dx1 * dx1 + dy1 * dy1) / (2.0 * scale * scale)) -
						40.0 * Math.Exp(-(dx2 * dx2 + dy2 * dy2) / (2.0 * scale * scale)));
					row[c] = new L16((byte)Math.Clamp(Math.Round(val), 0.0, 255.0));
				}
			}
		});

		return image;
	}

	private static Image<L16> Rotate90CounterClockwise(Image<L16> source)
	{
		var rotated = new Image<L16>(source.Height, source.Width);
		for (var r = 0; r < source.Height; r++)
		for (var c = 0; c < source.Width; c++)
			rotated[r, source.Width - 1 - c] = source[c, r];
		return rotated;
	}

	private static double CosineSimilarity(double[] a, double[] b)
	{
		var dot = 0.0;
		var normA = 0.0;
		var normB = 0.0;
		for (var i = 0; i < a.Length; i++)
		{
			dot += a[i] * b[i];
			normA += a[i] * a[i];
			normB += b[i] * b[i];
		}

		return dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
	}

	[Fact]
	public void CreateDescriptors_Returns128DimensionalUnitVectorWithClampedElements()
	{
		using var img = CreateGaussianBlobPatch(65, 4.0, 4.0, 2.0);
		var gaussians = new List<Image<L16>> { img, img, img };
		var keypoints = new List<Keypoint> { new(32, 32, 1, 25.0) };

		var descriptors = Sift.CreateDescriptors(keypoints, gaussians, 0);

		var desc = Assert.Single(descriptors).Descriptor;
		Assert.Equal(128, desc.Length);

		var norm = Math.Sqrt(desc.Sum(v => v * v));
		Assert.InRange(norm, 0.999999, 1.000001);
		Assert.All(desc, v => Assert.True(v is >= 0.0 and <= 0.25));
	}

	[Fact]
	public void CreateDescriptors_UniformImage_ReturnsZeroDescriptorWithoutNaN()
	{
		var gaussians = TestHelpers.CreateGaussians(3, 40, 40);
		try
		{
			var keypoints = new List<Keypoint> { new(20, 20, 1, 0.0) };

			var descriptors = Sift.CreateDescriptors(keypoints, gaussians, 0);

			var desc = Assert.Single(descriptors).Descriptor;
			Assert.Equal(128, desc.Length);
			Assert.All(desc, v => Assert.Equal(0.0, v));
		}
		finally
		{
			foreach (var g in gaussians) g.Dispose();
		}
	}

	[Fact]
	public void CreateDescriptors_Rotated90DegreesCCW_ProducesMatchingDescriptor()
	{
		using var img = CreateGaussianBlobPatch(65, 4.0, 5.0, 2.0);
		using var rotatedImg = Rotate90CounterClockwise(img);

		var kpOriginal = Sift.AssignOrientation(new LocalizedImageCoordinate(1, 32, 32), img)[0];
		var kpRotated = Sift.AssignOrientation(new LocalizedImageCoordinate(1, 32, 32), rotatedImg)[0];

		var descOriginal = Sift.CreateDescriptors([kpOriginal], [img, img], 0)[0];
		var descRotated = Sift.CreateDescriptors([kpRotated], [rotatedImg, rotatedImg], 0)[0];

		var similarity = CosineSimilarity(descOriginal.Descriptor, descRotated.Descriptor);
		Assert.True(similarity > 0.99,
			$"Expected near-identical descriptors after 90° rotation, got cosine similarity {similarity}");
	}

	[Fact]
	public void CreateDescriptors_ContrastScaled_ProducesInvariantDescriptor()
	{
		using var img1 = CreateGaussianBlobPatch(65, 4.0, 5.0, 2.0);
		using var img2 = CreateGaussianBlobPatch(65, 4.0, 5.0, 2.0, 0.5);

		var kp1 = Sift.AssignOrientation(new LocalizedImageCoordinate(1, 32, 32), img1)[0];
		var kp2 = Sift.AssignOrientation(new LocalizedImageCoordinate(1, 32, 32), img2)[0];

		var desc1 = Sift.CreateDescriptors([kp1], [img1, img1], 0)[0];
		var desc2 = Sift.CreateDescriptors([kp2], [img2, img2], 0)[0];

		var similarity = CosineSimilarity(desc1.Descriptor, desc2.Descriptor);
		Assert.True(similarity > 0.99, $"Expected contrast-invariant descriptors, got cosine similarity {similarity}");
	}
}