"""
Simple Custom Tokenizer Implementation - Learn by Building!
"""

from collections import Counter
from typing import List, Dict


# ============================================================================
# 1. CHARACTER-LEVEL TOKENIZER (Simplest)
# ============================================================================

class CharTokenizer:
    """Each character becomes a token"""
    
    def __init__(self):
        self.char_to_id = {}
        self.id_to_char = {}
    
    def build_vocab(self, texts):
        """Create vocabulary from texts"""
        # Get all unique characters
        all_chars = set(''.join(texts))
        
        # Add special tokens + all characters
        vocab_items = ['<PAD>', '<UNK>'] + sorted(all_chars)
        self.char_to_id = {ch: idx for idx, ch in enumerate(vocab_items)}
        self.id_to_char = {idx: ch for ch, idx in self.char_to_id.items()}
        
        print(f"✓ CharTokenizer built: {len(self.char_to_id)} tokens")
    
    def encode(self, text):
        """Text → Token IDs"""
        return [self.char_to_id.get(ch, 1) for ch in text]  # 1 = <UNK>
    
    def decode(self, ids):
        """Token IDs → Text"""
        return ''.join([self.id_to_char.get(i, '<UNK>') for i in ids])


# ============================================================================
# 2. WORD-LEVEL TOKENIZER
# ============================================================================

class WordTokenizer:
    """Each word becomes a token"""
    
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.word_to_id = {}
        self.id_to_word = {}
    
    def build_vocab(self, texts):
        """Create vocabulary from most common words"""
        # Count all words
        word_counts = Counter()
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
        
        # Keep most common words
        common_words = word_counts.most_common(self.vocab_size - 2)
        vocab = ['<PAD>', '<UNK>'] + [word for word, _ in common_words]
        
        self.word_to_id = {word: idx for idx, word in enumerate(vocab)}
        self.id_to_word = {idx: word for word, idx in self.word_to_id.items()}
        
        print(f"✓ WordTokenizer built: {len(self.word_to_id)} tokens")
    
    def encode(self, text):
        """Text → Token IDs"""
        words = text.lower().split()
        return [self.word_to_id.get(word, 1) for word in words]  # 1 = <UNK>
    
    def decode(self, ids):
        """Token IDs → Text"""
        words = [self.id_to_word.get(i, '<UNK>') for i in ids]
        return ' '.join(words)


# ============================================================================
# 3. BYTE PAIR ENCODING (BPE) - Like GPT models!
# ============================================================================

class SimpleBPE:
    """
    Subword tokenizer - learns to merge frequent character pairs
    This is what GPT-2, GPT-3, GPT-4 use (with more sophistication)
    """
    
    def __init__(self, num_merges=100):
        self.num_merges = num_merges
        self.merges = []
        self.vocab = {}
    
    def get_stats(self, words):
        """Count adjacent character pairs"""
        pairs = Counter()
        for word, freq in words.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i+1])] += freq
        return pairs
    
    def merge_pair(self, pair, words):
        """Merge most frequent pair"""
        new_words = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        
        for word in words:
            new_word = word.replace(bigram, replacement)
            new_words[new_word] = words[word]
        return new_words
    
    def build_vocab(self, texts):
        """Train BPE"""
        print(f"Training BPE with {self.num_merges} merges...")
        
        # Count words
        word_freqs = Counter()
        for text in texts:
            word_freqs.update(text.lower().split())
        
        # Convert to character sequences
        words = {}
        for word, freq in word_freqs.items():
            words[' '.join(word) + ' _'] = freq  # _ marks word boundary
        
        # Perform merges
        for i in range(self.num_merges):
            pairs = self.get_stats(words)
            if not pairs:
                break
            
            best = max(pairs, key=pairs.get)
            words = self.merge_pair(best, words)
            self.merges.append(best)
            
            if (i + 1) % 20 == 0:
                print(f"  ... {i + 1} merges done")
        
        # Build final vocabulary
        tokens = set()
        for word in words:
            tokens.update(word.split())
        
        self.vocab = {token: idx for idx, token in enumerate(sorted(tokens))}
        print(f"✓ BPE built: {len(self.vocab)} tokens, {len(self.merges)} merges")
    
    def tokenize_word(self, word):
        """Apply BPE merges to a single word"""
        word = ' '.join(word) + ' _'
        for pair in self.merges:
            bigram = ' '.join(pair)
            replacement = ''.join(pair)
            word = word.replace(bigram, replacement)
        return word.split()
    
    def encode(self, text):
        """Text → Tokens (strings)"""
        words = text.lower().split()
        tokens = []
        for word in words:
            tokens.extend(self.tokenize_word(word))
        return tokens
    
    def show_encoding(self, text):
        """Show how text is tokenized"""
        tokens = self.encode(text)
        print(f"'{text}' → {tokens}")


# ============================================================================
# DEMO TIME!
# ============================================================================

print("\n" + "="*70)
print("CUSTOM TOKENIZER TUTORIAL")
print("="*70 + "\n")

# Training data
corpus = [
    "The cat sat on the mat",
    "The dog sat on the log", 
    "Cats and dogs are pets",
    "I love my pet cat",
    "The mat is comfortable",
    "Machine learning is amazing",
    "I am learning to code tokenizers",
    "Python is great for AI"
]

test_text = "The cat is learning Python"

print("📚 Training Corpus:")
for i, text in enumerate(corpus, 1):
    print(f"  {i}. {text}")
print(f"\n🧪 Test Text: '{test_text}'")
print()

# 1. Character Tokenizer
print("\n" + "-"*70)
print("1️⃣  CHARACTER TOKENIZER")
print("-"*70)
char_tok = CharTokenizer()
char_tok.build_vocab(corpus)

encoded = char_tok.encode(test_text)
decoded = char_tok.decode(encoded)

print(f"Original : '{test_text}'")
print(f"Encoded  : {encoded}")
print(f"Decoded  : '{decoded}'")
print(f"Tokens   : {len(encoded)} characters")


# 2. Word Tokenizer  
print("\n" + "-"*70)
print("2️⃣  WORD TOKENIZER")
print("-"*70)
word_tok = WordTokenizer(vocab_size=50)
word_tok.build_vocab(corpus)

encoded = word_tok.encode(test_text)
decoded = word_tok.decode(encoded)

print(f"Original : '{test_text}'")
print(f"Encoded  : {encoded}")
print(f"Decoded  : '{decoded}'")
print(f"Tokens   : {len(encoded)} words")


# 3. BPE Tokenizer
print("\n" + "-"*70)
print("3️⃣  BPE (SUBWORD) TOKENIZER - Like GPT!")
print("-"*70)
bpe_tok = SimpleBPE(num_merges=50)
bpe_tok.build_vocab(corpus)

tokens = bpe_tok.encode(test_text)
print(f"\nOriginal : '{test_text}'")
print(f"Tokens   : {tokens}")
print(f"Count    : {len(tokens)} subword tokens")

print("\n📋 First 10 learned merges:")
for i, (a, b) in enumerate(bpe_tok.merges[:10], 1):
    print(f"  {i}. '{a}' + '{b}' → '{a}{b}'")


# Show how different words tokenize
print("\n🔍 How BPE tokenizes different words:")
test_words = ["learning", "Python", "amazing", "tokenization"]
for word in test_words:
    bpe_tok.show_encoding(word)


print("\n" + "="*70)
print("📊 COMPARISON")
print("="*70)
print(f"Character Tokenizer : {len(char_tok.char_to_id):>6} tokens (one per character)")
print(f"Word Tokenizer      : {len(word_tok.word_to_id):>6} tokens (one per word)")
print(f"BPE Tokenizer       : {len(bpe_tok.vocab):>6} tokens (subword units)")

print("\n" + "="*70)
print("✨ KEY INSIGHTS")
print("="*70)
print("""
1. CHARACTER TOKENIZER:
   ✓ Pros: Small vocabulary, no unknown words
   ✗ Cons: Very long sequences, hard to learn meaning

2. WORD TOKENIZER:
   ✓ Pros: Captures word meaning directly
   ✗ Cons: Huge vocabulary, many unknown words

3. BPE (Subword):
   ✓ Pros: Best of both! Handles new words, reasonable vocab size
   ✓ This is why GPT models use it!
   
💡 Modern models (GPT-4, LLaMA, etc.) use advanced BPE variants
""")

print("\n🎓 Next Steps:")
print("  1. Try adding more merges to BPE")
print("  2. Train on a larger corpus")
print("  3. Compare how each tokenizer handles rare words")
print("  4. Look into SentencePiece or tiktoken for production use")
print()
