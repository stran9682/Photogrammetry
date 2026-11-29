using Photogrammetry;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;

var image = Image.Load<L16>("input.jpeg"); // storing pixels as L16 converts to greyscale

Sift.CreateFeatures(image);