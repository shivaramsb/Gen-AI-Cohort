"""
Custom Tokenizer Implementations
This file demonstrates different approaches to building tokenizers from scratch
"""

import re
from collections import Counter, defaultdict
from typing import List, Dict, Tuple


# ============================================================================
# 1. SIMPLE CHARACTER-LEVEL TOKENIZER
# ============================================================================

class CharacterTokenizer:
    """Simplest tokenizer - treats each character as a token"""
    
    def __init__(self):
        self.char_to_id: Dict[str, int] = {}
        self.id_to_char: Dict[int, str] = {}
        self.vocab_size = 0
    
    def fit(self, texts: List[str]):
        """Build vocabulary from training texts"""
        # Get all unique characters
        all_chars = set(''.join(texts))
        
        # Add special tokens
        self.char_to_id = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        
        # Add characters to vocabulary
        for idx, char in enumerate(sorted(all_chars), start=4):
            self.char_to_id[char] = idx
        
        # Create reverse mapping
        self.id_to_char = {v: k for k, v in self.char_to_id.items()}
        self.vocab_size = len(self.char_to_id)
        
        print(f"Character Tokenizer - Vocab Size: {self.vocab_size}")
    
    def encode(self, text: str) -> List[int]:
        """Convert text to token IDs"""
        return [self.char_to_id.get(char, self.char_to_id['<UNK>']) 
                for char in text]
    
    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text"""
        return ''.join([self.id_to_char.get(idx, '<UNK>') 
                       for idx in token_ids])


# ============================================================================
# 2. WORD-LEVEL TOKENIZER (WITH WHITESPACE SPLITTING)
# ============================================================================

class WordTokenizer:
    """Simple word-level tokenizer using whitespace"""
    
    def __init__(self, max_vocab_size: int = 10000):
        self.max_vocab_size = max_vocab_size
        self.word_to_id: Dict[str, int] = {}
        self.id_to_word: Dict[int, str] = {}
        self.vocab_size = 0
    
    def fit(self, texts: List[str]):
        """Build vocabulary from training texts"""
        # Count word frequencies
        word_counts = Counter()
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
        
        # Add special tokens
        self.word_to_id = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        
        # Add most common words up to max_vocab_size
        most_common = word_counts.most_common(self.max_vocab_size - 4)
        for idx, (word, _) in enumerate(most_common, start=4):
            self.word_to_id[word] = idx
        
        # Create reverse mapping
        self.id_to_word = {v: k for k, v in self.word_to_id.items()}
        self.vocab_size = len(self.word_to_id)
        
        print(f"Word Tokenizer - Vocab Size: {self.vocab_size}")
    
    def encode(self, text: str) -> List[int]:
        """Convert text to token IDs"""
        words = text.lower().split()
        return [self.word_to_id.get(word, self.word_to_id['<UNK>']) 
                for word in words]
    
    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text"""
        words = [self.id_to_word.get(idx, '<UNK>') for idx in token_ids]
        return ' '.join(words)


# ============================================================================
# 3. SUBWORD TOKENIZER (BYTE PAIR ENCODING - BPE)
# ============================================================================

class BPETokenizer:
    """
    Byte Pair Encoding (BPE) Tokenizer
    Used by GPT-2, GPT-3, and many modern models
    """
    
    def __init__(self, num_merges: int = 100):
        self.num_merges = num_merges
        self.vocab: Dict[str, int] = {}
        self.merges: List[Tuple[str, str]] = []
        self.id_to_token: Dict[int, str] = {}
    
    def _get_stats(self, words: Dict[str, int]) -> Dict[Tuple[str, str], int]:
        """Count frequency of adjacent token pairs"""
        pairs = defaultdict(int)
        for word, freq in words.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs
    
    def _merge_vocab(self, pair: Tuple[str, str], words: Dict[str, int]) -> Dict[str, int]:
        """Merge the most frequent pair in vocabulary"""
        new_words = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        
        for word in words:
            new_word = word.replace(bigram, replacement)
            new_words[new_word] = words[word]
        
        return new_words
    
    def fit(self, texts: List[str]):
        """Train BPE on corpus"""
        # Initialize vocabulary with characters
        word_freqs = Counter()
        for text in texts:
            words = text.lower().split()
            word_freqs.update(words)
        
        # Convert words to character sequences with end token
        vocab = {}
        for word, freq in word_freqs.items():
            vocab[' '.join(list(word)) + ' </w>'] = freq
        
        # Perform merges
        for i in range(self.num_merges):
            pairs = self._get_stats(vocab)
            if not pairs:
                break
            
            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            vocab = self._merge_vocab(best_pair, vocab)
            self.merges.append(best_pair)
        
        # Build final vocabulary
        tokens = set()
        for word in vocab.keys():
            tokens.update(word.split())
        
        # Add special tokens and assign IDs
        self.vocab = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        for idx, token in enumerate(sorted(tokens), start=4):
            self.vocab[token] = idx
        
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        
        print(f"BPE Tokenizer - Vocab Size: {len(self.vocab)}")
        print(f"Number of merges performed: {len(self.merges)}")
    
    def _tokenize_word(self, word: str) -> List[str]:
        """Apply BPE merges to a word"""
        word = ' '.join(list(word)) + ' </w>'
        
        for pair in self.merges:
            bigram = ' '.join(pair)
            replacement = ''.join(pair)
            word = word.replace(bigram, replacement)
        
        return word.split()
    
    def encode(self, text: str) -> List[int]:
        """Encode text using BPE"""
        words = text.lower().split()
        tokens = []
        
        for word in words:
            word_tokens = self._tokenize_word(word)
            for token in word_tokens:
                tokens.append(self.vocab.get(token, self.vocab['<UNK>']))
        
        return tokens
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text"""
        tokens = [self.id_to_token.get(idx, '<UNK>') for idx in token_ids]
        text = ''.join(tokens).replace('</w>', ' ').strip()
        return text


# ============================================================================
# 4. REGEX-BASED TOKENIZER (MORE SOPHISTICATED)
# ============================================================================

class RegexTokenizer:
    """
    Tokenizer using regex patterns (similar to GPT-4)
    Handles punctuation, numbers, and words more intelligently
    """
    
    def __init__(self, max_vocab_size: int = 10000):
        self.max_vocab_size = max_vocab_size
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        # Pattern to split text more intelligently
    
    def fit(self, texts: List[str]):
        """Build vocabulary from texts"""
        token_counts = Counter()
        
        for text in texts:
            # Use regex to split text
            tokens = re.findall(r"\w+|[^\w\s]", text.lower())
            token_counts.update(tokens)
        
        # Add special tokens
        self.token_to_id = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        
        # Add most common tokens
        most_common = token_counts.most_common(self.max_vocab_size - 4)
        for idx, (token, _) in enumerate(most_common, start=4):
            self.token_to_id[token] = idx
        
        # Create reverse mapping
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        
        print(f"Regex Tokenizer - Vocab Size: {len(self.token_to_id)}")
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs"""
        tokens = re.findall(r"\w+|[^\w\s]", text.lower())
        return [self.token_to_id.get(token, self.token_to_id['<UNK>']) 
                for token in tokens]
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text"""
        tokens = [self.id_to_token.get(idx, '<UNK>') for idx in token_ids]
        # Simple joining - might need more sophisticated logic
        result = ''
        for i, token in enumerate(tokens):
            if token.isalnum() or token == '<UNK>':
                if i > 0 and (tokens[i-1].isalnum() or tokens[i-1] == '<UNK>'):
                    result += ' '
            result += token
        return result


# ============================================================================
# DEMO: Test all tokenizers
# ============================================================================

if __name__ == "__main__":
    # Training corpus
    training_texts = [
        "Hello world! This is a tokenizer.",
        "I am learning to build tokenizers from scratch.",
        "Tokenization is the first step in NLP.",
        "The Eiffel Tower is in Paris and is a famous landmark.",
        "Python is a great programming language for AI and machine learning."
    ]
    
    test_text = "Hello! I am learning Python for AI."
    
    print("=" * 70)
    print("CUSTOM TOKENIZER DEMONSTRATIONS")
    print("=" * 70)
    
    # 1. Character Tokenizer
    print("\n1. CHARACTER TOKENIZER")
    print("-" * 70)
    char_tokenizer = CharacterTokenizer()
    char_tokenizer.fit(training_texts)
    
    encoded = char_tokenizer.encode(test_text)
    decoded = char_tokenizer.decode(encoded)
    print(f"Original: {test_text}")
    print(f"Encoded:  {encoded}")
    print(f"Decoded:  {decoded}")
    
    # 2. Word Tokenizer
    print("\n2. WORD TOKENIZER")
    print("-" * 70)
    word_tokenizer = WordTokenizer(max_vocab_size=50)
    word_tokenizer.fit(training_texts)
    
    encoded = word_tokenizer.encode(test_text)
    decoded = word_tokenizer.decode(encoded)
    print(f"Original: {test_text}")
    print(f"Encoded:  {encoded}")
    print(f"Decoded:  {decoded}")
    
    # 3. BPE Tokenizer
    print("\n3. BPE TOKENIZER (Subword)")
    print("-" * 70)
    bpe_tokenizer = BPETokenizer(num_merges=50)
    bpe_tokenizer.fit(training_texts)
    
    encoded = bpe_tokenizer.encode(test_text)
    decoded = bpe_tokenizer.decode(encoded)
    print(f"Original: {test_text}")
    print(f"Encoded:  {encoded}")
    print(f"Decoded:  {decoded}")
    print(f"\nSample merges: {bpe_tokenizer.merges[:10]}")
    
    # 4. Regex Tokenizer
    print("\n4. REGEX TOKENIZER")
    print("-" * 70)
    regex_tokenizer = RegexTokenizer(max_vocab_size=100)
    regex_tokenizer.fit(training_texts)
    
    encoded = regex_tokenizer.encode(test_text)
    decoded = regex_tokenizer.decode(encoded)
    print(f"Original: {test_text}")
    print(f"Encoded:  {encoded}")
    print(f"Decoded:  {decoded}")
    
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print(f"Character Tokenizer Vocab Size: {char_tokenizer.vocab_size}")
    print(f"Word Tokenizer Vocab Size:      {word_tokenizer.vocab_size}")
    print(f"BPE Tokenizer Vocab Size:       {len(bpe_tokenizer.vocab)}")
    print(f"Regex Tokenizer Vocab Size:     {len(regex_tokenizer.token_to_id)}")
