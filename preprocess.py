import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Ensure NLTK resources are downloaded
def setup_nltk():
    required_resources = {
        'stopwords': 'corpora/stopwords',
        'punkt': 'tokenizers/punkt',
        'wordnet': 'corpora/wordnet',
        'omw-1.4': 'corpora/omw-1.4'
    }
    
    for resource_name, resource_path in required_resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(resource_name, quiet=True)
            except Exception as e:
                print(f"Error downloading NLTK resource {resource_name}: {e}")

# Run NLTK downloads
setup_nltk()

# Initialize Lemmatizer and Stopwords
lemmatizer = WordNetLemmatizer()
try:
    stop_words = set(stopwords.words('english'))
except Exception:
    stop_words = set()

def preprocess_text(text: str) -> str:
    """
    Preprocess raw email text by:
    1. Lowercasing
    2. Removing punctuation
    3. Tokenizing
    4. Removing stopwords
    5. Lemmatizing tokens
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Tokenize text
    try:
        tokens = word_tokenize(text)
    except Exception:
        # Fallback tokenization by split if word_tokenize fails
        tokens = text.split()
        
    # Remove stopwords and lemmatize
    cleaned_tokens = []
    for word in tokens:
        # Filter out stopwords and non-alphanumeric tokens
        if word not in stop_words and word.isalnum():
            # Lemmatize the word
            lemmatized_word = lemmatizer.lemmatize(word)
            cleaned_tokens.append(lemmatized_word)
            
    return " ".join(cleaned_tokens)
