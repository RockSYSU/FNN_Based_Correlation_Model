import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load Excel data
data = pd.read_excel('datas.xlsx', sheet_name='Sheet1')

# Extract input features and target columns (corrected column names to match data)
features = data[['dry_density', 'moisture_content', 'liquid_limit', 'plastic_limit', 'porosity_ratio']]
friction_target = data['Angle_of_internal_friction']
cohesive_target = data['cohesive_force']

# Convert data to numpy arrays
X = features.values
y_friction = friction_target.values.reshape(-1, 1)
y_cohesive = cohesive_target.values.reshape(-1, 1)

# Standardize data
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

scaler_y_friction = StandardScaler()
y_friction_scaled = scaler_y_friction.fit_transform(y_friction)

scaler_y_cohesive = StandardScaler()
y_cohesive_scaled = scaler_y_cohesive.fit_transform(y_cohesive)

# Split dataset: 80% training, 20% validation
X_train_fr, X_val_fr, y_train_fr, y_val_fr = train_test_split(X_scaled, y_friction_scaled, test_size=0.2, random_state=42)
X_train_co, X_val_co, y_train_co, y_val_co = train_test_split(X_scaled, y_cohesive_scaled, test_size=0.2, random_state=42)

# Convert to PyTorch tensors
X_train_fr = torch.tensor(X_train_fr, dtype=torch.float32)
y_train_fr = torch.tensor(y_train_fr, dtype=torch.float32)
X_val_fr = torch.tensor(X_val_fr, dtype=torch.float32)
y_val_fr = torch.tensor(y_val_fr, dtype=torch.float32)

X_train_co = torch.tensor(X_train_co, dtype=torch.float32)
y_train_co = torch.tensor(y_train_co, dtype=torch.float32)
X_val_co = torch.tensor(X_val_co, dtype=torch.float32)
y_val_co = torch.tensor(y_val_co, dtype=torch.float32)

# Define BP neural network model
class BPNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(BPNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out

# Training function (with learning rate scheduler)
def train_model(model, X_train, y_train, X_val, y_val, epochs=1000, lr=0.001):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50, verbose=True)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        # Validation loss
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val)
        scheduler.step(val_loss)

        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}')

    return model

# Evaluation function (calculate R², MAE, RMSE)
def evaluate_model(model, X_val, y_val, scaler_y, model_name):
    model.eval()
    with torch.no_grad():
        predictions = model(X_val).numpy()
        predictions = scaler_y.inverse_transform(predictions)  # Inverse standardization
        y_val_original = scaler_y.inverse_transform(y_val.numpy())

    mse = mean_squared_error(y_val_original, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_val_original, predictions)
    r2 = r2_score(y_val_original, predictions)

    # Save predictions to CSV
    results_df = pd.DataFrame({
        'Actual': y_val_original.flatten(),
        'Predicted': predictions.flatten()
    })
    results_df.to_csv(f'{model_name}_predictions.csv', index=False)

    return mse, rmse, mae, r2, predictions, y_val_original

# Initialize and train friction angle model
input_size = 5
hidden_size = 6
output_size = 1

print("Training friction angle model...")
friction_model = BPNet(input_size, hidden_size, output_size)
friction_model = train_model(friction_model, X_train_fr, y_train_fr, X_val_fr, y_val_fr)

# Initialize and train cohesive force model
print("Training cohesive force model...")
cohesive_model = BPNet(input_size, hidden_size, output_size)
cohesive_model = train_model(cohesive_model, X_train_co, y_train_co, X_val_co, y_val_co)

# Evaluate friction angle model
mse_fr, rmse_fr, mae_fr, r2_fr, pred_fr, true_fr = evaluate_model(friction_model, X_val_fr, y_val_fr, scaler_y_friction, 'friction')
print("\nFriction angle validation results:")
print(f"R²: {r2_fr:.4f}, MAE: {mae_fr:.4f}, RMSE: {rmse_fr:.4f}, MSE: {mse_fr:.4f}")
print("Sample predictions (first 5):")
for i in range(5):
    print(f"Predicted: {pred_fr[i][0]:.2f}, Actual: {true_fr[i][0]:.2f}")

# Evaluate cohesive force model
mse_co, rmse_co, mae_co, r2_co, pred_co, true_co = evaluate_model(cohesive_model, X_val_co, y_val_co, scaler_y_cohesive, 'cohesive')
print("\nCohesive force validation results:")
print(f"R²: {r2_co:.4f}, MAE: {mae_co:.4f}, RMSE: {rmse_co:.4f}, MSE: {mse_co:.4f}")
print("Sample predictions (first 5):")
for i in range(5):
    print(f"Predicted: {pred_co[i][0]:.2f}, Actual: {true_co[i][0]:.2f}")