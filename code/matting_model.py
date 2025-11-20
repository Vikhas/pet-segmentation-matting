import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

class MattingModel(keras.Model):
    """
    Simple matting model inspired by MODNet architecture.
    Takes image + trimap as input and outputs alpha matte.
    """
    
    def __init__(self, img_size=128):
        super(MattingModel, self).__init__()
        self.img_size = img_size
        
        # Encoder
        self.conv1 = layers.Conv2D(32, 3, padding='same', activation='relu')
        self.conv2 = layers.Conv2D(64, 3, padding='same', activation='relu')
        self.pool1 = layers.MaxPooling2D(2)
        
        self.conv3 = layers.Conv2D(128, 3, padding='same', activation='relu')
        self.conv4 = layers.Conv2D(128, 3, padding='same', activation='relu')
        self.pool2 = layers.MaxPooling2D(2)
        
        self.conv5 = layers.Conv2D(256, 3, padding='same', activation='relu')
        self.conv6 = layers.Conv2D(256, 3, padding='same', activation='relu')
        
        # Decoder
        self.up1 = layers.UpSampling2D(2)
        self.conv7 = layers.Conv2D(128, 3, padding='same', activation='relu')
        self.conv8 = layers.Conv2D(128, 3, padding='same', activation='relu')
        
        self.up2 = layers.UpSampling2D(2)
        self.conv9 = layers.Conv2D(64, 3, padding='same', activation='relu')
        self.conv10 = layers.Conv2D(32, 3, padding='same', activation='relu')
        
        # Output layer - alpha matte
        self.output_layer = layers.Conv2D(1, 1, activation='sigmoid', padding='same')
        
    def call(self, inputs, training=False):
        # inputs: [image, trimap] concatenated along channel dimension
        # Expected shape: (batch, height, width, 4) - 3 for RGB + 1 for trimap
        
        # Encoder
        x = self.conv1(inputs)
        x = self.conv2(x)
        skip1 = x
        x = self.pool1(x)
        
        x = self.conv3(x)
        x = self.conv4(x)
        skip2 = x
        x = self.pool2(x)
        
        x = self.conv5(x)
        x = self.conv6(x)
        
        # Decoder with skip connections
        x = self.up1(x)
        x = tf.concat([x, skip2], axis=-1)
        x = self.conv7(x)
        x = self.conv8(x)
        
        x = self.up2(x)
        x = tf.concat([x, skip1], axis=-1)
        x = self.conv9(x)
        x = self.conv10(x)
        
        # Output alpha matte
        alpha = self.output_layer(x)
        
        return alpha
    
    def get_config(self):
        """Return the config of the model for serialization"""
        config = super(MattingModel, self).get_config()
        config.update({"img_size": self.img_size})
        return config
    
    @classmethod
    def from_config(cls, config):
        """Create model from config"""
        # Remove any extra keys that aren't constructor arguments
        img_size = config.pop('img_size', 128)
        return cls(img_size=img_size)

def create_matting_model(img_size=128):
    """
    Create and compile matting model.
    
    Args:
        img_size: Input image size
        
    Returns:
        Compiled Keras model
    """
    model = MattingModel(img_size=img_size)
    
    # Compile with appropriate loss
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss=matting_loss,
        metrics=['mae']
    )
    
    return model

def matting_loss(y_true, y_pred):
    """
    Custom loss function for matting.
    Combines alpha prediction loss and compositional loss.
    
    Args:
        y_true: Ground truth alpha matte
        y_pred: Predicted alpha matte
        
    Returns:
        Combined loss value
    """
    # Alpha prediction loss (L1)
    alpha_loss = tf.reduce_mean(tf.abs(y_true - y_pred))
    
    # Gradient loss to preserve edges
    def gradient_loss(true, pred):
        true_grad_x = true[:, :, 1:, :] - true[:, :, :-1, :]
        true_grad_y = true[:, 1:, :, :] - true[:, :-1, :, :]
        pred_grad_x = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        pred_grad_y = pred[:, 1:, :, :] - pred[:, :-1, :, :]
        
        grad_loss = tf.reduce_mean(tf.abs(true_grad_x - pred_grad_x)) + \
                   tf.reduce_mean(tf.abs(true_grad_y - pred_grad_y))
        return grad_loss
    
    grad_loss = gradient_loss(y_true, y_pred)
    
    # Combined loss
    total_loss = alpha_loss + 0.5 * grad_loss
    
    return total_loss

def prepare_matting_data(images, trimaps, masks):
    """
    Prepare data for matting model training.
    
    Args:
        images: RGB images (batch, height, width, 3)
        trimaps: Trimaps (batch, height, width, 1)
        masks: Ground truth alpha mattes (batch, height, width, 1)
        
    Returns:
        X: Input data (images + trimaps)
        y: Ground truth alpha mattes
    """
    # Normalize trimap to [0, 1]
    trimaps_norm = trimaps / 255.0
    
    # Concatenate image and trimap
    X = tf.concat([images, trimaps_norm], axis=-1)
    
    # Masks are already in [0, 1] range
    y = masks
    
    return X, y

if __name__ == "__main__":
    # Test model creation
    print("Creating matting model...")
    model = create_matting_model(img_size=128)
    
    # Test with dummy data
    dummy_image = tf.random.normal((2, 128, 128, 3))
    dummy_trimap = tf.random.uniform((2, 128, 128, 1), 0, 255)
    dummy_input = tf.concat([dummy_image, dummy_trimap/255.0], axis=-1)
    
    output = model(dummy_input)
    print(f"✅ Model output shape: {output.shape}")
    print("✅ Matting model created successfully!")
