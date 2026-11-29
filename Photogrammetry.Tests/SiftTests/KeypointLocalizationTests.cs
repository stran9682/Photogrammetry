using PhotogrammetryLibrary;

namespace Photogrammetry.Tests;

public class KeypointLocalizationTests
{
	[Fact]
	public void LocalizeAndOrientKeypoints_LowContrastExtremum_IsRejected()
	{
		var dogOctave = TestHelpers.CreateDogOctave();
		var gaussians = TestHelpers.CreateGaussians();

		// A very weak peak: center is 257.0f (contrast ~ 257/65535 = 0.0039, well below 0.03 threshold)
		dogOctave[2][5, 5] = 257.0f;
		var extrema = new List<ImageCoordinate> { new(2, 5, 5) };

		var keypoints = Sift.LocalizeAndOrientKeypoints(extrema, dogOctave, gaussians);

		Assert.Empty(keypoints);
	}

	[Fact]
	public void LocalizeAndOrientKeypoints_HighContrastBlob_IsRetained()
	{
		var dogOctave = TestHelpers.CreateDogOctave();
		var gaussians = TestHelpers.CreateGaussians();

		// Create a strong, symmetric paraboloid peak centered at [5, 5, 2]:
		// Peak value 60 * 257 = 15420f (contrast ~ 15420/65535 = 0.235 > 0.03)
		for (var l = 0; l < 5; l++)
		for (var r = 0; r < 10; r++)
		for (var c = 0; c < 10; c++)
		{
			var dr = r - 5;
			var dc = c - 5;
			var dl = l - 2;
			var val = (60f - 6f * (dr * dr + dc * dc + dl * dl)) * 257f;
			dogOctave[l][r, c] = Math.Max(0f, val);
		}

		var extrema = new List<ImageCoordinate> { new(2, 5, 5) };

		var keypoints = Sift.LocalizeAndOrientKeypoints(extrema, dogOctave, gaussians);

		Assert.NotEmpty(keypoints);
		Assert.All(keypoints, kp =>
		{
			Assert.Equal(5, kp.Column);
			Assert.Equal(5, kp.Row);
			Assert.Equal(2, kp.Layer);
		});
	}

	[Fact]
	public void LocalizeAndOrientKeypoints_SingularHessian_IsRejected()
	{
		var dogOctave = TestHelpers.CreateDogOctave();
		var gaussians = TestHelpers.CreateGaussians();

		// A linear ramp has zero second derivatives, causing Hessian to be all zeros (singular)
		for (var l = 0; l < 5; l++)
		for (var r = 0; r < 10; r++)
		for (var c = 0; c < 10; c++)
			dogOctave[l][r, c] = (10f * r + 10f * c) * 257f;

		var extrema = new List<ImageCoordinate> { new(2, 5, 5) };

		var keypoints = Sift.LocalizeAndOrientKeypoints(extrema, dogOctave, gaussians);

		// With singular Hessian, CalculateOffset returns null, rejecting the keypoint
		Assert.Empty(keypoints);
	}

	[Fact]
	public void LocalizeAndOrientKeypoints_NegativeDeterminant_IsRejected()
	{
		var dogOctave = TestHelpers.CreateDogOctave();
		var gaussians = TestHelpers.CreateGaussians();

		// Saddle-like curvature around center: dxx > 0, dyy < 0 => detH < 0
		// f(r, c, l) = (50 + 10*(c-5)^2 - 10*(r-5)^2 - 5*(l-2)^2) * 257
		for (var l = 0; l < 5; l++)
		for (var r = 0; r < 10; r++)
		for (var c = 0; c < 10; c++)
		{
			var dr = r - 5;
			var dc = c - 5;
			var dl = l - 2;
			dogOctave[l][r, c] = (50f + 10f * (dc * dc) - 10f * (dr * dr) - 5f * (dl * dl)) * 257f;
		}

		var extrema = new List<ImageCoordinate> { new(2, 5, 5) };

		var keypoints = Sift.LocalizeAndOrientKeypoints(extrema, dogOctave, gaussians);

		Assert.Empty(keypoints);
	}

	[Fact]
	public void LocalizeAndOrientKeypoints_OutOfBoundsShift_IsRejected()
	{
		var dogOctave = TestHelpers.CreateDogOctave();
		var gaussians = TestHelpers.CreateGaussians();

		// Paraboloid centered at row -2 (outside valid bounds):
		// This creates a strong directional gradient pulling the coordinate past the row=0 boundary
		for (var l = 0; l < 5; l++)
		for (var r = 0; r < 10; r++)
		for (var c = 0; c < 10; c++)
		{
			var dr = r - -2;
			var dc = c - 5;
			var dl = l - 2;
			var val = (100f - 5f * (dr * dr + dc * dc + dl * dl)) * 257f;
			dogOctave[l][r, c] = Math.Max(0f, val);
		}

		// Initial coordinate at valid interior point [2, 5, 2]
		var extrema = new List<ImageCoordinate> { new(2, 5, 5) };

		var keypoints = Sift.LocalizeAndOrientKeypoints(extrema, dogOctave, gaussians);

		// Coordinate shifts towards negative rows and is discarded when going out of bounds
		Assert.Empty(keypoints);
	}

	[Fact]
	public void LocalizeAndOrientKeypoints_ShiftsCoordinateToPeakOnConvergence()
	{
		var dogOctave = TestHelpers.CreateDogOctave(5, 15, 15);
		var gaussians = TestHelpers.CreateGaussians(6, 15, 15);

		// Peak is at [6, 6, 2], but initial guess is at [5, 5, 2].
		// Paraboloid centered at (6, 6, 2):
		for (var l = 0; l < 5; l++)
		for (var r = 0; r < 15; r++)
		for (var c = 0; c < 15; c++)
		{
			var dr = r - 6;
			var dc = c - 6;
			var dl = l - 2;
			var val = (80f - 5f * (dr * dr + dc * dc + dl * dl)) * 257f;
			dogOctave[l][r, c] = Math.Max(0f, val);
		}

		var initialCoordinate = new[] { 5, 5, 2 };
		var extrema = new List<ImageCoordinate> { new(2, 5, 5) };

		var keypoints = Sift.LocalizeAndOrientKeypoints(extrema, dogOctave, gaussians);

		Assert.NotEmpty(keypoints);
		// LocalizeExtremum should iterate Newton steps and shift coordinate to the true peak at (col 6, row 6, layer 2)
		Assert.All(keypoints, kp =>
		{
			Assert.Equal(6, kp.Column);
			Assert.Equal(6, kp.Row);
			Assert.Equal(2, kp.Layer);
		});
	}

	[Fact]
	public void LocalizeAndOrientKeypoints_SubPixelPeak_PreservesFractionalCoordinatesAndScale()
	{
		var dogOctave = TestHelpers.CreateDogOctave(5, 15, 15);
		var gaussians = TestHelpers.CreateGaussians(6, 15, 15);
		try
		{
			const double peakCol = 6.25;
			const double peakRow = 5.75;
			const double peakLayer = 2.2;

			for (var l = 0; l < 5; l++)
			for (var r = 0; r < 15; r++)
			for (var c = 0; c < 15; c++)
			{
				var dr = r - peakRow;
				var dc = c - peakCol;
				var dl = l - peakLayer;
				dogOctave[l][r, c] = (float)((80.0 - 5.0 * (dr * dr + dc * dc + dl * dl)) * 257.0);
			}

			var extrema = new List<ImageCoordinate> { new(2, 6, 6) };
			var keypoints = Sift.LocalizeAndOrientKeypoints(extrema, dogOctave, gaussians);

			Assert.NotEmpty(keypoints);
			Assert.All(keypoints, kp =>
			{
				Assert.InRange(kp.Column, peakCol - 1e-4, peakCol + 1e-4);
				Assert.InRange(kp.Row, peakRow - 1e-4, peakRow + 1e-4);
				Assert.InRange(kp.Layer, peakLayer - 1e-4, peakLayer + 1e-4);
			});
		}
		finally
		{
			foreach (var g in gaussians) g.Dispose();
		}
	}

	[Fact]
	public void LocalizeAndOrientKeypoints_ZeroSpatialHessian_IsRejected()
	{
		var dogOctave = TestHelpers.CreateDogOctave(5, 15, 15);
		var gaussians = TestHelpers.CreateGaussians(6, 15, 15);
		try
		{
			// Pure scale extremum with zero spatial curvature (dxx = dyy = dxy = 0, dss != 0 -> detH == 0)
			for (var l = 0; l < 5; l++)
			for (var r = 0; r < 15; r++)
			for (var c = 0; c < 15; c++)
			{
				var dl = l - 2;
				dogOctave[l][r, c] = (50f - 10f * dl * dl) * 257f;
			}

			var extrema = new List<ImageCoordinate> { new(2, 7, 7) };
			var keypoints = Sift.LocalizeAndOrientKeypoints(extrema, dogOctave, gaussians);

			Assert.Empty(keypoints);
		}
		finally
		{
			foreach (var g in gaussians) g.Dispose();
		}
	}
}