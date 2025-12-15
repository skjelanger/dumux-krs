// 3D box (100µm)^3 with a spherical bubble in the middle
// mesh using: gmsh -3 channel_3d.geo -format msh2 -o channel_3d.msh

SetFactory("OpenCASCADE");

// Parameters smallchannel= 50, normal =100
Lx = 100e-6;
Ly = 100e-6;
Lz = 200e-6;

R  = 49.9e-6;

// Mesh sizes
// coarse, 20/30
// normal, 30/45
// fine, 40/60

cl1_  = Lx/20;
cl2_ = Lx/30;

Mesh.CharacteristicLengthMin = cl2_;
Mesh.CharacteristicLengthMax = cl1_;

// Geometry
Box(1)    = {0, 0, 0, Lx, Ly, Lz};
Sphere(2) = {Lx/2, Ly/2, Lz/2, R};

// Fluid domain = box minus sphere
BooleanDifference{ Volume{1}; Delete; }{ Volume{2}; Delete; }
