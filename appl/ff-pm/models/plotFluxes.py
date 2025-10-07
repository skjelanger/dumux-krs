# SPDX-FileCopyrightText: Copyright © DuMux-Course contributors, see AUTHORS.md in root folder
# SPDX-License-Identifier: GPL-3.0-or-later

import argparse
import json
import matplotlib.pyplot as plt

# Pass the json file an command line argument
parser = argparse.ArgumentParser(description='Process a JSON file for flux models coupling.')
parser.add_argument('--json-file', type=str, required=True,
                    help='Path to the JSON file (e.g., flux_models_coupling.json)')
args = parser.parse_args()

# JSON file
jsonFilePath = args.json_file
file = open(jsonFilePath)
fullEvaporationData = json.loads(file.read())

for key in fullEvaporationData:
    print("developing plot " + key)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    plt.title('Interfacial Evaporation Rate: ' + key, fontsize=24)
    plt.xlabel('Interface x')
    plt.ylabel('Evaporation flux')
    evaporationData = fullEvaporationData[key]
    coordinates = evaporationData["FaceCenterCoordinates"]
    timeSeries = evaporationData["Time"]
    xCoords = [x for x,y in coordinates]
    facewiseEvaporationResults = evaporationData["FaceEvaporation"]

    count = 0
    for time, results in zip(timeSeries, facewiseEvaporationResults):
        if (count%2 == 0 and time >= 1.0): # plot every 5th time step
            ax.plot(xCoords, results, label="{:0.3f}".format(time))
        count = count+1

    ax.legend(title="Time (s)")
    outputFig = plt.gcf()
    plt.show()
    outputFig.savefig('./EvaporationOverInterface_' + key + '.png', bbox_inches='tight')
    plt.clf()
    plt.close()
