"""Takes the results out of Abaqus. Run it with the Python of Abaqus:

    abaqus python read_odb.py EB.odb

Writes EB_load.csv (deflections and load) and EB_laminate.csv (strain along the laminate at every saved moment).
"""
from __future__ import print_function
import sys

from odbAccess import openOdb

name = sys.argv[-1]
odb = openOdb(name, readOnly=True)
step, part = odb.steps["PUSH"], list(odb.rootAssembly.instances.values())[0]
history = {}
for region in step.historyRegions.values():
    node = region.point.node
    if node is not None:
        for key, output in region.historyOutputs.items():
            history[node.label, key] = output.data
reference, middle = 999999, 1
force = dict(history[reference, "RF2"])
base = name[:-4] if name.endswith(".odb") else name

with open(base + "_load.csv", "w") as f:
    f.write("time_s,deflection_at_loads_mm,deflection_at_midspan_mm,total_load_kN\n")
    for (t, u), (_, w) in zip(history[reference, "U2"], history[middle, "U2"]):
        f.write("%.6g,%.6g,%.6g,%.6g\n" % (t, -u, -w, 2 * abs(force[t]) / 1000))          # half a beam was calculated

place = {}
for e in part.elementSets["FRP"].elements:
    place[e.label] = sum(part.getNodeFromLabel(n).coordinates[0] for n in e.connectivity) / 2
order = sorted(place, key=place.get)
with open(base + "_laminate.csv", "w") as f:
    f.write("time_s,total_load_kN," + ",".join("%.1f" % place[k] for k in order) + "\n")   # distance to midspan, mm
    for frame in step.frames:
        strain = dict((v.elementLabel, v.data[0]) for v in frame.fieldOutputs["E"].getSubset(region=part.elementSets["FRP"]).values)
        nearest = min(force, key=lambda t: abs(t - frame.frameValue))
        f.write("%.6g,%.6g," % (frame.frameValue, 2 * abs(force[nearest]) / 1000) + ",".join("%.4f" % (1000 * strain[k]) for k in order) + "\n")
odb.close()
print("written:", base + "_load.csv", base + "_laminate.csv")
