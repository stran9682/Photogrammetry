namespace PhotogrammetryLibrary;

/// <summary>
///     The location and orientation of a keypoint in its local octave scale space
/// </summary>
/// <param name="Column"></param>
/// <param name="Row"></param>
/// <param name="Layer">Index in the octave, or the power of k^n 𝛔 in the scale space</param>
/// <param name="Orientation">Measured as Cartesian CCW degrees</param>
/// <remarks>Coordinates are from the scaled image, rather than the original image's coordinates</remarks>
public readonly record struct Keypoint(double Column, double Row, double Layer, double Orientation);

public readonly record struct ImageCoordinate(int Layer, int Row, int Column);

public readonly record struct LocalizedImageCoordinate(double Layer, double Row, double Column);

public readonly record struct Feature(double X, double Y, double S, double[] Descriptor);