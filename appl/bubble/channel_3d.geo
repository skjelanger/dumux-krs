// 3D box (100µm)^3 with a spherical bubble in the middle
SetFactory("OpenCASCADE");

// Parameters
Lx = 100e-6;
Ly = 100e-6;
Lz = 100e-6;

R  = 30e-6;

// Mesh sizes
cl1_  = Lx/20;
cl2_ = Lx/40;

Mesh.CharacteristicLengthMin = cl2_;
Mesh.CharacteristicLengthMax = cl1_;

// Geometry
Box(1)    = {0, 0, 0, Lx, Ly, Lz};
Sphere(2) = {Lx/2, Ly/2, Lz/2, R};

// Fluid domain = box minus sphere
BooleanDifference{ Volume{1}; Delete; }{ Volume{2}; Delete; }
