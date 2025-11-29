import onnxruntime as ort
import numpy as np

class OnnxAgent:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.mask_name = self.session.get_inputs()[1].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, obs):
        # obs: (3, H, W)
        # Prepare input
        obs_batch = np.expand_dims(obs, axis=0).astype(np.float32)
        
        revealed = obs[0]
        flagged = obs[1]
        
        # Valid reveals: Not revealed AND Not flagged
        valid_reveals = ((revealed == 0) & (flagged == 0)).flatten()
        # Valid flags: Any unrevealed cell that is NOT already flagged (ban unflagging)
        valid_flags = ((revealed == 0) & (flagged == 0)).flatten()
        
        mask = np.concatenate([valid_reveals, valid_flags])
        mask_batch = np.expand_dims(mask, axis=0).astype(bool)
        
        # Run inference
        q_values = self.session.run(
            [self.output_name],
            {self.input_name: obs_batch, self.mask_name: mask_batch}
        )[0][0]
        
        # Mask invalid actions in Q-values for display/selection
        # (The model output might already be masked if the model does it, 
        # but let's be sure we select from valid ones)
        # In dqn.py, we masked with -1e9.
        # Here we should also ignore invalid actions.
        
        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            print("Warning: No valid actions available! Returning random action 0.")
            return 0
            
        valid_q = q_values[valid_indices]
        
        # Select action
        best_valid_idx = np.argmax(valid_q)
        action = valid_indices[best_valid_idx]
        
        # Debug info
        if np.random.rand() < 0.1: # Print occasionally
            print(f"Top Q: {valid_q[best_valid_idx]:.2f} (Action {action})")
            
        return action
