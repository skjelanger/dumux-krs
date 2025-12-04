import gmsh
import math

gmsh.initialize()
gmsh.model.add("BoxWithBubble")

# -----------------------------
# Parameters (in meters)
# -----------------------------
L = 100e-6       # box size: 100 µm
R = 20e-6        # bubble radius (change as you like)

# Some checks
if R >= L / 2:
    raise ValueError("Bubble radius R must be smaller than L/2")

# -----------------------------
# 1. Geometry (using OCC)
# -----------------------------
# Make the box centered at the origin: [-L/2, L/2]^3
box_tag = gmsh.model.occ.addBox(-L/2, -L/2, -L/2, L, L, L)

# Sphere (bubble) centered at the origin
sphere_tag = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, R)

# Fluid volume = box minus bubble (bubble is a hole)
out, _ = gmsh.model.occ.booleanDifference(
    [(3, box_tag)],
    [(3, sphere_tag)],
    removeObject=True,
    removeTool=True
)

# There should be exactly one fluid volume
fluid_volume_tag = out[0][1]

gmsh.model.occ.synchronize()

# -----------------------------
# 2. Mesh size control
# -----------------------------
# Simple global mesh-size setup (tune as needed)
h_min = L / 50.0
h_max = L / 20.0

gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h_min)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h_max)

# Optional: refine near the bubble by reducing mesh size on points near the origin
all_points = gmsh.model.getEntities(0)
for dim, tag in all_points:
    x, y, z = gmsh.model.getValue(dim, tag, [])
    r = math.sqrt(x**2 + y**2 + z**2)
    if r < R * 1.2:
        gmsh.model.mesh.setSize([(dim, tag)], h_min / 2.0)

# -----------------------------
# 3. Physical groups
# -----------------------------
# Fluid volume
pg_fluid = gmsh.model.addPhysicalGroup(3, [fluid_volume_tag])
gmsh.model.setPhysicalName(3, pg_fluid, "Fluid")

# Identify walls vs bubble surface using centers of mass of surfaces
walls = []
bubble_surfaces = []

surfaces = gmsh.model.getEntities(2)
for dim, tag in surfaces:
    x, y, z = gmsh.model.occ.getCenterOfMass(dim, tag)
    r = math.sqrt(x**2 + y**2 + z**2)
    # The bubble surface is around the origin, walls are further away
    if r < R * 0.5:
        bubble_surfaces.append(tag)
    else:
        walls.append(tag)

if bubble_surfaces:
    pg_bubble = gmsh.model.addPhysicalGroup(2, bubble_surfaces)
    gmsh.model.setPhysicalName(2, pg_bubble, "Bubble")

if walls:
    pg_walls = gmsh.model.addPhysicalGroup(2, walls)
    gmsh.model.setPhysicalName(2, pg_walls, "Walls")

# -----------------------------
# 4. Generate mesh & save
# -----------------------------
gmsh.model.mesh.generate(3)
gmsh.write("box_with_bubble.msh")

print("Mesh written to box_with_bubble.msh")

gmsh.finalize()
