# gp used
from alphagen.data.expression import Feature, Ref
from alphagen_qlib.weather_data import FeatureType, TargetType


PAR = Feature(FeatureType.PAR)
AirTemperature = Feature(FeatureType.AirTemperature)
AirPressure = Feature(FeatureType.AirPressure)
WindSpeed = Feature(FeatureType.WindSpeed)
WaterTemperature = Feature(TargetType.WaterTemperature)
target = Ref(WaterTemperature, -1)

# rl used
par = Feature(FeatureType.PAR)
airtemperature = Feature(FeatureType.AirTemperature)
airpressure = Feature(FeatureType.AirPressure)
windspeed = Feature(FeatureType.WindSpeed)
watertemperature = Feature(TargetType.WaterTemperature)
target = Ref(watertemperature, -1)