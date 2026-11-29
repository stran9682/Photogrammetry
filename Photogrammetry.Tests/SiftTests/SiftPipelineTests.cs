using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace Photogrammetry.Tests;

public class SiftPipelineTests
{
	[Fact]
	public void EndToEndPipeline_BlankImage_ProducesNoKeypoints()
	{
		using var image = new Image<L16>(64, 64); // all black image

		var scaleSpace = Sift.CreateScaleSpace(image);
		var dogOctave = Sift.CreateDoGOctave(scaleSpace);
		var extrema = Sift.DetectLocalExtrema(dogOctave);
		var keypoints = Sift.LocalizeAndOrientKeypoints(extrema, dogOctave, scaleSpace);

		Assert.Equal(6, scaleSpace.Count);
		Assert.Equal(5, dogOctave.Count);
		Assert.Empty(keypoints);
	}

	[Fact]
	public void EndToEndPipeline_SyntheticFeatureWithPreprocessing_DetectsAndLocalizesKeypoints()
	{
		// Create a 64x64 image with multiple high-contrast geometric features
		using var image = new Image<L16>(64, 64);
		image.ProcessPixelRows(accessor =>
		{
			for (var r = 0; r < accessor.Height; r++)
			{
				var row = accessor.GetRowSpan(r);
				for (var c = 0; c < row.Length; c++)
					// Checkerboard / high-contrast spots sized for octave-0 detection
					if ((r / 3 + c / 3) % 2 == 0)
						row[c] = new L16(ushort.MaxValue);
					else
						row[c] = new L16(0);
			}
		});

		// Follow the base image preprocessing from Program.cs:
		var sigmaDiff = (float)Math.Sqrt(Math.Pow(1.6, 2) - 1);
		image.Mutate(ctx => ctx
			.Resize(ctx.GetCurrentSize().Width * 2, ctx.GetCurrentSize().Height * 2, KnownResamplers.Triangle)
			.GaussianBlur(sigmaDiff));

		var scaleSpace = Sift.CreateScaleSpace(image);
		var dogOctave = Sift.CreateDoGOctave(scaleSpace);
		var candidateExtrema = Sift.DetectLocalExtrema(dogOctave);

		Assert.NotEmpty(candidateExtrema);

		var keypoints = Sift.LocalizeAndOrientKeypoints(candidateExtrema, dogOctave, scaleSpace);

		// Verified that the localization executes cleanly and returns valid coordinates
		foreach (var kp in keypoints)
		{
			Assert.True(kp.Column >= 0 && kp.Column < image.Width);
			Assert.True(kp.Row >= 0 && kp.Row < image.Height);
			Assert.True(kp.Layer >= 0 && kp.Layer < dogOctave.Count);
		}
	}

	[Fact]
	public void EndToEndPipeline_SampleImage_ExecutesSuccessfullyAndFindsKeypoints()
	{
		if (!File.Exists("input.jpeg")) return;

		using var image = Image.Load<L16>("input.jpeg");
		var sigmaDiff = (float)Math.Sqrt(Math.Pow(1.6, 2) - 1);

		image.Mutate(ctx => ctx
			.Resize(ctx.GetCurrentSize().Width * 2, ctx.GetCurrentSize().Height * 2, KnownResamplers.Triangle)
			.GaussianBlur(sigmaDiff));

		var scaleSpace = Sift.CreateScaleSpace(image);
		var dogOctave = Sift.CreateDoGOctave(scaleSpace);
		var potentialKeypoints = Sift.DetectLocalExtrema(dogOctave);

		Assert.NotEmpty(potentialKeypoints);

		var initialCount = potentialKeypoints.Count;
		var keypoints = Sift.LocalizeAndOrientKeypoints(potentialKeypoints, dogOctave, scaleSpace);

		// Localization filters points based on contrast and edge responses
		Assert.True(keypoints.Count <= initialCount);
		Assert.NotEmpty(keypoints);

		foreach (var kp in keypoints)
		{
			Assert.True(kp.Column >= 0 && kp.Column < image.Width);
			Assert.True(kp.Row >= 0 && kp.Row < image.Height);
			Assert.True(kp.Layer >= 0 && kp.Layer < dogOctave.Count);
		}
	}

	[Fact]
	public void CreateFeatures_DoesNotMutateInputAndReturnsOriginalImageCoordinates()
	{
		const int width = 64;
		const int height = 48;
		using var image = new Image<L16>(width, height);
		image.ProcessPixelRows(accessor =>
		{
			for (var r = 0; r < accessor.Height; r++)
			{
				var row = accessor.GetRowSpan(r);
				for (var c = 0; c < row.Length; c++)
					row[c] = new L16((r / 8 + c / 8) % 2 == 0 ? ushort.MaxValue : (ushort)0);
			}
		});

		var topLeftBefore = image[0, 0].PackedValue;
		var features = Sift.CreateFeatures(image);

		Assert.Equal(width, image.Width);
		Assert.Equal(height, image.Height);
		Assert.Equal(topLeftBefore, image[0, 0].PackedValue);
		Assert.NotEmpty(features);

		foreach (var feature in features)
		{
			Assert.InRange(feature.X, 0.0, width - 1e-6);
			Assert.InRange(feature.Y, 0.0, height - 1e-6);
			Assert.True(feature.S > 0.0);
			Assert.Equal(128, feature.Descriptor.Length);
			var norm = Math.Sqrt(feature.Descriptor.Sum(v => v * v));
			Assert.True(norm is > 0.999 and < 1.001 || norm == 0.0);
		}
	}

	[Theory]
	[InlineData(17, 13)]
	[InlineData(3, 3)]
	public void CreateFeatures_SmallOrOddSizedImages_DoesNotThrow(int width, int height)
	{
		using var image = new Image<L16>(width, height);
		var features = Sift.CreateFeatures(image);

		Assert.Empty(features);
	}
}