import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import custom_object_scope

# ────────────────────────────────────────────────
#   Load model parameters (will be loaded from saved file)
# ────────────────────────────────────────────────
MAX_ENCODER_LEN = None
MAX_DECODER_LEN = None

print("Loading model and tokenizer...")

model = None
tokenizer = None

try:
    # Try normal loading first
    model = load_model("chatbot_model.keras")
    print("Model loaded successfully (standard load)")
except Exception as e:
    print(f"Standard load failed: {e}")
    print("Trying with custom_object_scope fallback...")

    try:
        # Attempt to load with a dummy scope to bypass 'NotEqual' / custom layer issues
        # If you know the actual custom layer name, replace Lambda with the real class
        with custom_object_scope({'NotEqual': lambda x: x, 'Lambda': lambda x: x}):
            model = load_model("chatbot_model.keras")
        print("Model loaded successfully using custom_object_scope workaround")
    except Exception as e2:
        print(f"Custom scope load also failed: {e2}")
        print("\nRecommended next steps:")
        print("1. Re-run train.py → then try chat.py again")
        print("2. Change model.save() in train.py to model.save('chatbot_model.keras')")
        print("3. Use load_model('chatbot_model.keras') here instead")
        print("4. Check train.py for Lambda layers or custom masking code")
        exit(1)

# Load tokenizer and model parameters
try:
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    print("Tokenizer loaded successfully")
except Exception as e:
    print(f"Tokenizer loading failed: {e}")
    exit(1)

# Load model parameters
try:
    with open("model_params.pkl", "rb") as f:
        params = pickle.load(f)
    MAX_ENCODER_LEN = params['max_encoder_seq_length']
    MAX_DECODER_LEN = params['max_decoder_seq_length']
    print(f"Model parameters loaded: encoder_len={MAX_ENCODER_LEN}, decoder_len={MAX_DECODER_LEN}")
except Exception as e:
    print(f"Model parameters loading failed: {e}")
    print("Using default values (may cause errors if they don't match training)")
    MAX_ENCODER_LEN = 20
    MAX_DECODER_LEN = 22

# ─── Word <-> Index mappings ────────────────────────────────
word_index = tokenizer.word_index
index_word = {idx: word for word, idx in word_index.items()}

# Special tokens with safe defaults
START_TOKEN = word_index.get('<start>', word_index.get('start', 1))
END_TOKEN   = word_index.get('<end>',   word_index.get('end',   2))

print(f"START_TOKEN index: {START_TOKEN}")
print(f"END_TOKEN index:   {END_TOKEN}")

if START_TOKEN == 1:
    print("Warning: '<start>' not found in tokenizer -> using index 1")
if END_TOKEN == 2:
    print("Warning: '<end>' not found in tokenizer -> using index 2")

# ────────────────────────────────────────────────
#  Simple response generation using trained model
# ────────────────────────────────────────────────
def generate_response(sentence):
    sentence = sentence.lower().strip()
    if not sentence:
        return "(please type something)"

    # Prepare encoder input
    seq = tokenizer.texts_to_sequences([sentence])
    enc_input = pad_sequences(seq, maxlen=MAX_ENCODER_LEN, padding='post')
    
    # Debug: show what we're feeding the model
    print(f"\n[DEBUG] Input sequence: {seq}")
    print(f"[DEBUG] Encoder input shape: {enc_input.shape}")
    
    # Prepare decoder input with start token
    decoder_input = np.zeros((1, MAX_DECODER_LEN), dtype='int32')
    START_TOKEN = word_index.get('<start>', 1)
    END_TOKEN = word_index.get('<end>', 2)
    
    # Set start token at position 0
    decoder_input[0, 0] = START_TOKEN
    
    # Debug: show decoder input
    print(f"[DEBUG] Decoder input: {decoder_input[0]}")
    print(f"[DEBUG] START_TOKEN: {START_TOKEN}, END_TOKEN: {END_TOKEN}")
    
    # Get model prediction
    predictions = model.predict([enc_input, decoder_input], verbose=0)
    
    # Debug: show prediction shape and sample
    print(f"[DEBUG] Predictions shape: {predictions.shape}")
    print(f"[DEBUG] Sample prediction for position 0: {np.argmax(predictions[0, 0, :])}")
    
    # Convert predictions to words
    response_words = []
    for i in range(MAX_DECODER_LEN):
        # Get the prediction for current position
        predicted_index = np.argmax(predictions[0, i, :])
        
        # Debug: show each prediction
        word = index_word.get(predicted_index, f'[{predicted_index}]')
        print(f"[DEBUG] Position {i}: predicted {predicted_index} -> '{word}'")
        
        # Stop if we hit the end token
        if predicted_index == END_TOKEN:
            break
            
        # Get the word
        word = index_word.get(predicted_index, '')
        if word and word not in ['<start>', '<end>', '', '<unk>']:
            response_words.append(word)
    
    print(f"[DEBUG] Final response words: {response_words}")
    
    if not response_words:
        return "(couldn't generate a good reply)"
    
    return ' '.join(response_words)


# ────────────────────────────────────────────────
#  Main chat loop
# ────────────────────────────────────────────────
print("\nChatbot ready! Type your message (or 'exit' / 'quit' / 'bye' to stop)\n")

while True:
    try:
        user_input = input("You: ").strip()

        if user_input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
            print("Bot: Goodbye! 👋")
            break

        if not user_input:
            print("Bot: Say something...")
            continue

        print("Bot: ", end="", flush=True)
        response = generate_response(user_input)
        print(response + "\n")

    except KeyboardInterrupt:
        print("\nBot: Goodbye! 👋")
        break
    except Exception as e:
        print(f"\nOops... something broke: {e}\n")
        continue