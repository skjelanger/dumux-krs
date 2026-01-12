// 3D box (100µm)^3 with a spherical bubble in the middle for a full domain.
// mesh using: gmsh -3 channel_3d.geo -format msh2 -o channel_3d.msh

SetFactory("OpenCASCADE");

// User inputs
R = 48e-6;
Ntarget = 2000;

// Coarse ~ 100.000
// Normal ~ 300.000
// Fine ~ 400.000

// Domain size
Lx = 50e-6;
Ly = 50e-6;
Lz = 200e-6;

// Geometry
Box(1)    = {0, 0, 0, Lx, Ly, Lz};
Sphere(2) = {Lx, Ly, Lz/2, R};
BooleanDifference{ Volume{1}; Delete; }{ Volume{2}; Delete; }

// Volume
Vbox = Lx*Ly*Lz;
Vsph = (4.0/3.0) * Pi * (R*R*R);
V    = Vbox - Vsph;

// Empirical constant (tune once)
C = 3.75;

// Cube root without Pow()
x = C * V / Ntarget;
h = Exp(Log(x) / 3.0);

// Apply
Mesh.CharacteristicLengthMin = 0.8 * h;
Mesh.CharacteristicLengthMax = 1.2 * h;

Mesh.Algorithm3D = 1;

Printf("Estimated mesh size h = %g", h);

