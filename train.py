import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# =============================================================
# 1. Load data
# =============================================================

print("Loading data...")
input_texts = []
target_texts = []

with open('data.txt', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        # Assuming format:   question    answer     (separated by tab or multiple spaces)
        parts = line.split('\t')
        if len(parts) < 2:
            parts = line.split('  ')  # try double space if no tab
        if len(parts) >= 2:
            q = parts[0].strip()
            a = parts[1].strip()
            input_texts.append(q)
            # Add start and end tokens to target
            target_texts.append('<start> ' + a + ' <end>')

if not input_texts:
    print("Error: No valid question-answer pairs found in data.txt")
    exit(1)

print(f"Loaded {len(input_texts)} pairs")

# =============================================================
# 2. Tokenization
# =============================================================

print("Tokenizing...")
tokenizer = Tokenizer(filters='', lower=True)
tokenizer.fit_on_texts(input_texts + target_texts)

word_index = tokenizer.word_index
num_encoder_tokens = len(word_index) + 1   # +1 for padding token (index 0)
num_decoder_tokens = num_encoder_tokens     # usually same vocab

print(f"Vocabulary size: {num_encoder_tokens}")

# =============================================================
# 3. Calculate max lengths automatically (recommended)
# =============================================================

encoder_seqs = tokenizer.texts_to_sequences(input_texts)
decoder_seqs = tokenizer.texts_to_sequences(target_texts)

max_encoder_seq_length = max(len(s) for s in encoder_seqs) + 2  # small safety margin
max_decoder_seq_length = max(len(s) for s in decoder_seqs) + 2

# You can also set fixed values if you prefer:
# max_encoder_seq_length = 20
# max_decoder_seq_length = 22

print(f"Max encoder length: {max_encoder_seq_length}")
print(f"Max decoder length: {max_decoder_seq_length}")

# =============================================================
# 4. Convert to padded sequences
# =============================================================

encoder_input_data = pad_sequences(
    encoder_seqs,
    maxlen=max_encoder_seq_length,
    padding='post'
)

decoder_input_data = pad_sequences(
    decoder_seqs,
    maxlen=max_decoder_seq_length,
    padding='post'
)

# Target data = decoder_input shifted left by 1 (teacher forcing)
decoder_target_data = np.zeros((len(input_texts), max_decoder_seq_length, num_decoder_tokens), dtype='float32')

for i, seq in enumerate(decoder_seqs):
    for t, idx in enumerate(seq):
        if t > 0:
            # shift: timestep t in target corresponds to timestep t-1 in input
            decoder_target_data[i, t-1, idx] = 1.0

print("Data shapes:")
print("encoder_input_data  :", encoder_input_data.shape)
print("decoder_input_data  :", decoder_input_data.shape)
print("decoder_target_data :", decoder_target_data.shape)

# =============================================================
# 5. Hyperparameters
# =============================================================

embedding_dim = 64
latent_dim    = 128
batch_size    = 32
epochs        = 80   # start with 50–150, depending on data size

# =============================================================
# 6. Build model
# =============================================================

print("Building model...")

# Encoder
encoder_inputs = Input(shape=(None,), name='encoder_input')
encoder_embedding = Embedding(num_encoder_tokens, embedding_dim, mask_zero=True)(encoder_inputs)
encoder_lstm = LSTM(latent_dim, return_state=True, name='encoder_lstm')
encoder_outputs, state_h, state_c = encoder_lstm(encoder_embedding)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = Input(shape=(None,), name='decoder_input')
decoder_embedding_layer = Embedding(num_decoder_tokens, embedding_dim, mask_zero=True)
decoder_embedding = decoder_embedding_layer(decoder_inputs)
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, name='decoder_lstm')
decoder_outputs, _, _ = decoder_lstm(decoder_embedding, initial_state=encoder_states)
decoder_dense = Dense(num_decoder_tokens, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Full model
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)

model.compile(
    optimizer='rmsprop',
    loss='categorical_crossentropy'   # we use one-hot targets
)

model.summary()

# =============================================================
# 7. Train
# =============================================================

print("\nStarting training...\n")

model.fit(
    [encoder_input_data, decoder_input_data],
    decoder_target_data,
    batch_size=batch_size,
    epochs=epochs,
    validation_split=0.1,
    verbose=1
)

# =============================================================
# 8. Save
# =============================================================

model.save("chatbot_model.keras")
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# Save max lengths for consistency with chat.py
with open("model_params.pkl", "wb") as f:
    pickle.dump({
        'max_encoder_seq_length': max_encoder_seq_length,
        'max_decoder_seq_length': max_decoder_seq_length
    }, f)

print("\nTraining completed. Model and tokenizer saved.")