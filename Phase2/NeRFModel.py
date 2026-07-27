import torch
import torch.nn as nn

class NeRFmodel(nn.Module):
    def __init__(self, n_pos_freq=10, n_dirc_freq=4):
        super(NeRFmodel, self).__init__()
        
        # Positional encoding dimensions
        self.n_pos_freq = n_pos_freq
        self.n_dirc_freq = n_dirc_freq
        
        # Layers for processing γ(x)
        self.layers = nn.ModuleList([
            nn.Linear(6 * n_pos_freq + 3, 256),  # Input layer (encoded γ(x))
            nn.Linear(256, 256),
            nn.Linear(256, 256),
            nn.Linear(256, 256),
            nn.Linear(256 + (6 * n_pos_freq + 3), 256),  # Skip connection at layer 5
            nn.Linear(256, 256),
            nn.Linear(256, 256),
            nn.Linear(256, 256)
        ])
        
        # Output layers for σ and feature vector
        self.sigma_layer = nn.Linear(256, 1)   # Volume density σ
        self.feature_layer = nn.Linear(256, 256)  # Feature vector
        
        # Layers for processing γ(d)
        self.direction_layer = nn.Linear(6 * n_dirc_freq + 3 + 256, 128)
        self.rgb_layer = nn.Linear(128, 3)     # RGB output

    def positional_encoding(self,x, L):

        encoded = [x]
        for i in range(L):
            encoded.append(torch.sin(2**i * x))
            encoded.append(torch.cos(2**i * x))
        return torch.cat(encoded, dim=-1)
    
    def forward(self, pos, direction):

        
        # Positional encoding for spatial coordinates γ(x)
        encoded_pos = self.positional_encoding(pos, self.n_pos_freq)
        
        # Process γ(x) through hidden layers
        x = encoded_pos
        for i in range(len(self.layers)):
            if i == 4:  # Skip connection
                x = torch.cat([x, encoded_pos], dim=-1)
            x = torch.relu(self.layers[i](x))
        
        # Output σ and feature vector
        sigma = torch.relu(self.sigma_layer(x))
        feature_vector = self.feature_layer(x)
        
        # Positional encoding for viewing direction γ(d)
        encoded_dir = self.positional_encoding(direction, self.n_dirc_freq)
        
        # Concatenate feature vector with γ(d) and process through direction layers
        dir_input = torch.cat([feature_vector, encoded_dir], dim=-1)
        dir_output = torch.relu(self.direction_layer(dir_input))
        
        # Output RGB values
        rgb = torch.sigmoid(self.rgb_layer(dir_output))
        
        return rgb, sigma




class NeRFmodel2(nn.Module):
    def __init__(self):
        super(NeRFmodel2, self).__init__()
        
        # Layers for processing raw position coordinates
        self.layers = nn.ModuleList([
            nn.Linear(3, 256),  # Input layer (raw position coordinates)
            nn.Linear(256, 256),
            nn.Linear(256, 256),
            nn.Linear(256, 256),
            nn.Linear(256 + 3, 256),  # Skip connection with raw coordinates
            nn.Linear(256, 256),
            nn.Linear(256, 256),
            nn.Linear(256, 256)
        ])
        
        # Output layers for σ and feature vector
        self.sigma_layer = nn.Linear(256, 1)   # Volume density σ
        self.feature_layer = nn.Linear(256, 256)  # Feature vector
        
        # Layers for processing raw direction
        self.direction_layer = nn.Linear(3 + 256, 128)  # Raw direction + features
        self.rgb_layer = nn.Linear(128, 3)     # RGB output
    
    def forward(self, pos, direction):

        # Process raw position coordinates through hidden layers
        x = pos
        for i in range(len(self.layers)):
            if i == 4:  # Skip connection
                x = torch.cat([x, pos], dim=-1)
            x = torch.relu(self.layers[i](x))
        
        # Output σ and feature vector
        sigma = torch.relu(self.sigma_layer(x))
        feature_vector = self.feature_layer(x)
        
  
        dir_input = torch.cat([feature_vector, direction], dim=-1)
        dir_output = torch.relu(self.direction_layer(dir_input))
        
        # Output RGB values
        rgb = torch.sigmoid(self.rgb_layer(dir_output))
        
        return rgb, sigma
