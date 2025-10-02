import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os
import glob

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

        

    
    return line,

def plot_static(file_path, color_linestyle_code):
    colors = ['red', 'blue', 'yellow','green']
    linestyles = ['-', '--', '-.', ':']
    # Plot static data first
    sw_static, pc_static = read_and_parse_data(file_path)
    if sw_static.size > 0:
        ax.plot(sw_static, pc_static, label=file_path, color=colors[color_linestyle_code], linestyle=linestyles[color_linestyle_code], linewidth=5)
        print("Static data plotted successfully.")
    else:
        print("No static data to plot.")

    # Adjust the plot limits automatically
    ax.set_xlim(0, 1)
    ax.set_ylim(pc_static.min(), pc_static.max())



# Specify the path to your simulation results file

pattern = os.path.join('.', 'static*.txt')

# Find the files
files_static = glob.glob(pattern)

# Optional: Print the results
# print(files_starting_with_static)
#file_path_static = 'static_pc_sw.txt'

# --- Plotting setup ---
fig, ax = plt.subplots(figsize=(12, 8))

color_linestyle_code = 0

for file_path in files_static:
    plot_static(file_path,color_linestyle_code)
    color_linestyle_code = +1

# Set labels and title
ax.set_xlabel('Sw [-]', fontsize=24)
ax.set_ylabel('Pc [Pa]', fontsize=24)
ax.grid(True)
ax.legend()
ax.legend()
# Show the plot
plt.show()
