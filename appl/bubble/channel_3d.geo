// 3D box (100µm)^3 with a spherical bubble in the middle
// mesh using: gmsh -3 channel_3d.geo -format msh2 -o channel_3d.msh

SetFactory("OpenCASCADE");

// Parameters
Lx = 100e-6;
Ly = 100e-6;
Lz = 120e-6;

R  = 40e-6;

// Mesh sizes
// coarse, 20/30
// normal, 40/60
// fine,   60/80

cl1_  = Lx/60;
cl2_ = Lx/80;

Mesh.CharacteristicLengthMin = cl2_;
Mesh.CharacteristicLengthMax = cl1_;

// Geometry
Box(1)    = {0, 0, 0, Lx, Ly, Lz};
Sphere(2) = {Lx/2, Ly/2, Lz/2, R};

// Fluid domain = box minus sphere
BooleanDifference{ Volume{1}; Delete; }{ Volume{2}; Delete; }
