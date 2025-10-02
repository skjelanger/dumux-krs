import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os

script_directory = os.getcwd()
# Change to the correct directory to find the data file.
relative_build_path = "build-cmake/exercises/exercise-porenetwork"

# Combine the paths to get the absolute path
build_directory = os.path.abspath(os.path.join(script_directory, relative_build_path))
os.chdir(build_directory)


def read_and_parse_data(file_path):
    """
    Function to read data from the text file and parse specific columns.
    It handles potential file errors and inconsistent formatting.
    """
    try:
        # Using pandas to read the file, which is robust for this data format.
        # sep='\s+' handles multiple spaces as a single delimiter.
        # skiprows=1 skips the header line that is malformed.
        df = pd.read_csv(file_path, sep='\s+', skiprows=1)
        
        # Check if the required columns exist.
        if 'swAveraged' in df.columns and 'globalPc' in df.columns:
            sw_data = df['swAveraged'].values
            pc_data = df['globalPc'].values
            return sw_data, pc_data
        else:
            print("Required columns not found in file.")
            return np.array([]), np.array([])

    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return np.array([]), np.array([])
    except pd.errors.ParserError as e:
        # Handle cases where the file might be incomplete or corrupted during writing
        print(f"Pandas ParserError: {e}")
        return np.array([]), np.array([])
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return np.array([]), np.array([])

def animate(i, file_path_dynamic, file_path_dynamic_eq, line_dynamic, line_dynamic_eq, ax):
    """
    This function updates the data for BOTH dynamic plots in each frame.
    """
    # Read data from the first dynamic file
    sw_data, pc_data = read_and_parse_data(file_path_dynamic)
    if len(sw_data) > 0 and len(pc_data) > 0:
        line_dynamic.set_data(sw_data, pc_data)
    
    # Read data from the second dynamic file
    sw_eq_data, pc_eq_data = read_and_parse_data(file_path_dynamic_eq)
    if len(sw_eq_data) > 0 and len(pc_eq_data) > 0:
        line_dynamic_eq.set_data(sw_eq_data, pc_eq_data)

    
    return line_dynamic, line_dynamic_eq

        

    
    return line,

def plot_static(file_path):
    # Plot static data first
    sw_static, pc_static = read_and_parse_data(file_path)
    if sw_static.size > 0:
        ax.plot(sw_static, pc_static, label='Static PNM: Pc-Sw Curve', color='green', linestyle='-', linewidth=5)
        print("Static data plotted successfully.")
    else:
        print("No static data to plot.")

    # Adjust the plot limits automatically
    ax.set_xlim(0, 1)
    ax.set_ylim(pc_static.min(), pc_static.max())



# Specify the path to your simulation results file
file_path_static = 'static_pc_sw.txt'
file_path_dynamic = 'dynamic_pc_sw.txt'
file_path_dynamic_eq = 'eqPoints_dynamic_pc_sw.txt'

# --- Plotting setup ---
fig, ax = plt.subplots(figsize=(12, 8))

plot_static(file_path_static)
# Initialize the dynamic plot line
# We need a separate line object to animate
# Initialize the two dynamic plot lines
line_dynamic, = ax.plot([], [], label='Dynamic PNM: Pc-Sw Curve', color='red', linestyle="--", linewidth=3)
line_dynamic_eq, = ax.plot([], [], label='Dynamic PNM: Equilibrium Pc-Sw Curve', color='black', marker='o', linewidth=1, markersize=8)
# Create ONE animation instance
ani = animation.FuncAnimation(
    fig,
    animate,
    fargs=(file_path_dynamic, file_path_dynamic_eq, line_dynamic, line_dynamic_eq, ax),
    interval=1000,
    blit=False
)
# Set labels and title
ax.set_xlabel('Sw [-]', fontsize=24)
ax.set_ylabel('Pc [Pa]', fontsize=24)
ax.grid(True)
ax.legend()
ax.legend()
# Show the plot
plt.show()
