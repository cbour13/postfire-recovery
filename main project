import ee
ee.Initialize(project="forest-project-512319")
fires = ee.FeatureCollection("USFS/GTAC/MTBS/burned_area_boundaries/v1")
california = ee.FeatureCollection("TIGER/2018/States").filter(ee.Filter.eq("NAME", "California"))

candidates = (fires
    .filterBounds(california)
    .filter(ee.Filter.eq("Incid_Type", "Wildfire"))
    .filter(ee.Filter.gte("Ig_Date", ee.Date("2017-01-01").millis()))
    .filter(ee.Filter.lt("Ig_Date", ee.Date("2021-01-01").millis()))
    .sort("BurnBndAc", False)
    .limit(60))

for f in candidates.getInfo()["features"]:
    p = f["properties"]
    print(p["Event_ID"], p["Incid_Name"], ee.Date(p["Ig_Date"]).format("YYYY-MM-dd").getInfo(), round(p["BurnBndAc"]))

import pandas as pd
print(pd.read_csv("extract/fires.csv"))