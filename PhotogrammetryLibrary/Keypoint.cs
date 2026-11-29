namespace PhotogrammetryLibrary;

public readonly record struct Keypoint(int Column, int Row, int Layer, double Orientation);

public readonly record struct Coordinate(int Layer, int Row, int Column);