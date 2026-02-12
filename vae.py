"""
Variational Autoencoder (VAE) with Convolutional Layers on MNIST
Binarized MNIST dataset
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np

# --------------------------
# 1. Load and preprocess MNIST
# --------------------------
(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()

# Binarize the data
x_train = (x_train / 255.0 > 0.5).astype("float32")
x_test = (x_test / 255.0 > 0.5).astype("float32")

# Reshape for Conv2D
x_train = np.expand_dims(x_train, -1)  # (28,28,1)
x_test = np.expand_dims(x_test, -1)

# --------------------------
# 2. Sampling layer for VAE
# --------------------------
class Sampling(layers.Layer):
    """Uses (z_mean, z_log_var) to sample z"""
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# --------------------------
# 3. Encoder
# --------------------------
latent_dim = 2  # Small latent space for simplicity

encoder_inputs = layers.Input(shape=(28, 28, 1))
x = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(encoder_inputs)
x = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
x = layers.Flatten()(x)
x = layers.Dense(16, activation="relu")(x)
z_mean = layers.Dense(latent_dim)(x)
z_log_var = layers.Dense(latent_dim)(x)
z = Sampling()([z_mean, z_log_var])
encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

# --------------------------
# 4. Decoder
# --------------------------
latent_inputs = layers.Input(shape=(latent_dim,))
x = layers.Dense(7*7*64, activation="relu")(latent_inputs)
x = layers.Reshape((7, 7, 64))(x)
x = layers.Conv2DTranspose(64, 3, strides=2, activation="relu", padding="same")(x)
x = layers.Conv2DTranspose(32, 3, strides=2, activation="relu", padding="same")(x)
decoder_outputs = layers.Conv2DTranspose(1, 3, activation="sigmoid", padding="same")(x)
decoder = Model(latent_inputs, decoder_outputs, name="decoder")

# --------------------------
# 5. VAE Model
# --------------------------
class VAE(Model):
    """Variational Autoencoder combining encoder and decoder"""
    def __init__(self, encoder, decoder, **kwargs):
        super(VAE, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
    
    def compile(self, optimizer):
        super(VAE, self).compile()
        self.optimizer = optimizer
        self.loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
    
    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            reconstruction_loss = self.loss_fn(data, reconstruction) * 28 * 28
            kl_loss = -0.5 * tf.reduce_sum(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1
            )
            total_loss = tf.reduce_mean(reconstruction_loss + kl_loss)
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        return {
            "loss": total_loss,
            "reconstruction_loss": tf.reduce_mean(reconstruction_loss),
            "kl_loss": tf.reduce_mean(kl_loss)
        }

# --------------------------
# 6. Main function
# --------------------------
def main():
    vae = VAE(encoder, decoder)
    vae.compile(optimizer=tf.keras.optimizers.Adam())
    
    # Training (commented out since code not executed)
     vae.fit(x_train, epochs=10, batch_size=128, validation_data=(x_test, None))
    
    # Example: Generating samples (not executed)
     z_samples = np.random.normal(size=(16, latent_dim))
     generated = vae.decoder.predict(z_samples)
     print("Generated samples shape:", generated.shape)

if __name__ == "__main__":
    main()
