namespace PhotogrammetryLibrary;

/// <summary>
///     The location of a keypoint in its local octave space
/// </summary>
/// <param name="Column"></param>
/// <param name="Row"></param>
/// <param name="Layer">Index in the octave</param>
/// <param name="Orientation">Measured as Cartesian CCW degrees</param>
public readonly record struct Keypoint(int Column, int Row, int Layer, double Orientation);

public readonly record struct Coordinate(int Layer, int Row, int Column);