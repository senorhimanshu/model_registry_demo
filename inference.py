# inference

import mlflow.pyfunc
import pandas as pd

# Load model
model_uri = "file:///C:/himanshu/ds/campusx/model_registry_demo/mlruns/903048611980880656/c2719111408144f4bb8cb0297678c4d6/artifacts/random_forest"
model = mlflow.pyfunc.load_model(model_uri=model_uri)

# Inspect model metadata
model_meta = mlflow.models.get_model_info(model_uri)
print("Model Info:", model_meta)

# You can also inspect input schema directly
input_schema = model_meta.signature.inputs
print("Expected schema:", input_schema)

# Example: create DataFrame using schema column names
columns = [col.name for col in input_schema]  # extract names
values = [[1, 85, 66, 29, 0, 26.6, 0.351, 31]]  # your sample row

data = pd.DataFrame(values, columns=columns)

print(model.predict(data))


# from mlflow.tracking import MlflowClient

# client = MlflowClient()
# mv = client.get_model_version("diabetes-rf", 3)
# print(mv.source)   # check if artifact path looks weird
