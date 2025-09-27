from mlflow.tracking import MlflowClient

# Initialize the MLflow Client
client = MlflowClient()

# Define the model name and version
model_name = "diabetes-rf"
model_version = "3"  # Replace with the specific version number you want to transition

# Transition the model version to a new stage
new_stage = "Production"  # Possible values: "None", "Staging", "Production", "Archived"
client.transition_model_version_stage(
    name=model_name,
    version=model_version,
    stage=new_stage,
    archive_existing_versions=True  # Set to True if you want to archive existing versions in the target stage, if stage is "Staging" then keep it False. if stage is "Production" then make it True.
)

print(f"Model version {model_version} transitioned to {new_stage}")

# get and print the updated model version information
model_version_info = client.get_model_version(name=model_name, version=model_version)
print("\nUpdated Model Version Information:")
print(f"Version: {model_version_info.version}")
print(f"Stage: {model_version_info.current_stage}")
print(f"Source: {model_version_info.source}")
print(f"Run ID: {model_version_info.run_id}")
print(f"Description: {model_version_info.description}")

# List all versions of the model to verify the transition
print("\nAll Versions of the Model:")
registered_model = client.get_registered_model(name=model_name)
if registered_model.latest_versions is not None:
    for mv in registered_model.latest_versions:
        print(f"Version: {mv.version}, Stage: {mv.current_stage}, Run ID: {mv.run_id}, Description: {mv.description}")
else:
    print("No versions found for the registered model.")

