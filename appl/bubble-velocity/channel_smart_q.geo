// 3D box (100µm)^3 with a spherical bubble in the middle, for a quarterized domain.
// mesh using: gmsh -3 channel_smart_q.geo -format msh2 -o channel_r40_coarse_quart.msh

SetFactory("OpenCASCADE");

// User inputs (passed directly from bubble-velocity-mesher.py)
//C = 0.8;
//R = 15e-6;
//Ntarget = 20000;

// Coarse ~ 20.000
// Normal ~ 200.000
// Fine ~ 400.000

// Domain size
Lx = 100e-6;
Ly = 100e-6;
Lz = 200e-6;

// Geometry
Box(1)    = {0, 0, 0, Lx/2, Ly/2, Lz};
Sphere(2) = {0, 0, Lz/2, R};
Box(3)    = {0, 0, 0, (Lx/2), (Ly/2), Lz};

// Bubble clipped to safe region
bubble[] = BooleanIntersection{ Volume{2}; Delete; }{ Volume{3}; Delete; };

// Subtract clipped bubble from outer box
fluid[] = BooleanDifference{ Volume{1}; Delete; }{ Volume{bubble[]}; Delete; };

Mesh.SaveAll = 0;
Physical Volume("fluid") = { fluid[] };

// Volume
Vbox = Lx*Ly*Lz;
Vsph = (4.0/3.0) * Pi * (R*R*R);
V    = Vbox - Vsph;

// Cube root without Pow()
x = C * V / Ntarget;
h = Exp(Log(x) / 3.0);

// Apply
Mesh.CharacteristicLengthMin = 0.8 * h;
Mesh.CharacteristicLengthMax = 1.2 * h;

Mesh.Algorithm3D = 1;

Printf("Estimated mesh size h = %g", h);
