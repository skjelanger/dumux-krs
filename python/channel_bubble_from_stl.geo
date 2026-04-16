// Quarter box with a bubble imported from STL
// Python will replace the __...__ placeholders before calling gmsh.
//
// Assumptions:
// 1) __BUBBLE_STL__ is already in meters
// 2) __BUBBLE_STL__ is already translated into the box position
// 3) The STL is a closed surface representing the cavity boundary

Merge "__BUBBLE_STL__";

// Turn STL triangles into discrete geometry
angle = 40 * Pi / 180;
curveAngle = 180 * Pi / 180;
ClassifySurfaces{angle, 1, 1, curveAngle};
CreateGeometry;

// Capture all imported bubble surfaces as one inner loop
Surface Loop(1000) = Surface{:};

// Parameters injected by Python
Lx = __Lx__;
Ly = __Ly__;
Lz = __Lz__;
R  = __R__;
Ntarget = __Ntarget__;
C = __C__;

// Mesh-size estimate
// For the quarterized case, keep the same simple estimate as before:
// Vguess = box volume - quarter-sphere volume
Vbox   = (2*Lx) * (2*Ly) * Lz;
VsphQ  = (Pi * 4 / 3.0) * R * R * R;
Vguess = Vbox - VsphQ;

x = C * Vguess / Ntarget;
h = Exp(Log(x) / 3.0);

// Outer quarter box, created manually so we do not rely on OCC booleans
Point(20001) = {-Lx,  -Ly,  Lz/2,  h};
Point(20002) = {Lx, -Ly,  Lz/2,  h};
Point(20003) = {Lx, Ly, Lz/2,  h};
Point(20004) = {-Lx,  Ly, Lz/2,  h};

Point(20005) = {-Lx,  -Ly,  -Lz/2, h};
Point(20006) = {Lx, -Ly,  -Lz/2, h};
Point(20007) = {Lx, Ly, -Lz/2, h};
Point(20008) = {-Ly,  Ly, -Lz/2, h};

// Bottom z=0
Line(20101) = {20001, 20002};
Line(20102) = {20002, 20003};
Line(20103) = {20003, 20004};
Line(20104) = {20004, 20001};

// Top z=Lz
Line(20105) = {20005, 20006};
Line(20106) = {20006, 20007};
Line(20107) = {20007, 20008};
Line(20108) = {20008, 20005};

// Vertical edges
Line(20109) = {20001, 20005};
Line(20110) = {20002, 20006};
Line(20111) = {20003, 20007};
Line(20112) = {20004, 20008};

// Plane surfaces of the box
Curve Loop(20201) = {20101, 20102, 20103, 20104};           // z=0
Plane Surface(20301) = {20201};

Curve Loop(20202) = {20105, 20106, 20107, 20108};           // z=Lz
Plane Surface(20302) = {20202};

Curve Loop(20203) = {20101, 20110, -20105, -20109};         // y=0
Plane Surface(20303) = {20203};

Curve Loop(20204) = {20103, 20112, -20107, -20111};         // y=Ly
Plane Surface(20304) = {20204};

Curve Loop(20205) = {20104, 20109, -20108, -20112};         // x=0
Plane Surface(20305) = {20205};

Curve Loop(20206) = {20102, 20111, -20106, -20110};         // x=Lx
Plane Surface(20306) = {20206};

// Outer shell
Surface Loop(20401) = {20301, 20302, 20303, 20304, 20305, 20306};

// Fluid volume = outer box minus imported STL cavity
Volume(20501) = {20401, 1000};

// Global meshing settings
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.MeshSizeExtendFromBoundary = 1;

Mesh.CharacteristicLengthMin = 0.8 * h;
Mesh.CharacteristicLengthMax = 1.2 * h;

Mesh.Algorithm3D = 1;
Mesh.SaveAll = 0;

// Physical groups
Physical Volume("fluid") = {20501};

Physical Surface("zmin") = {20301};
Physical Surface("zmax") = {20302};
Physical Surface("ymin") = {20303};
Physical Surface("ymax") = {20304};
Physical Surface("xmin") = {20305};
Physical Surface("xmax") = {20306};

Printf("Estimated mesh size h = %g", h);