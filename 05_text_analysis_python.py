# ============================================================
# TEXT ANALYSIS - WORD COUNT & MORE IN PYTHON
# Beginner-friendly text analysis with sample text
# ============================================================

# pip install nltk wordcloud matplotlib pandas collections

import re
import string
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

print("=" * 60)
print("  TEXT ANALYSIS - WORD COUNT IN PYTHON")
print("=" * 60)


# ============================================================
# STEP 1: SAMPLE TEXT (Famous passage)
# ============================================================
# Using a famous public domain text (Shakespeare)
sample_text = """
To be or not to be that is the question
Whether tis nobler in the mind to suffer
The slings and arrows of outrageous fortune
Or to take arms against a sea of troubles
And by opposing end them To die to sleep
No more and by a sleep to say we end
The heartache and the thousand natural shocks
That flesh is heir to tis a consummation
Devoutly to be wished To die to sleep
To sleep perchance to dream ay there is the rub
For in that sleep of death what dreams may come
When we have shuffled off this mortal coil
Must give us pause there is the respect
That makes calamity of so long life
"""

# More text for demonstration
extra_text = """
Python is a powerful programming language used for data science
Machine learning and artificial intelligence are growing fields
Data analysis helps businesses make better decisions
Natural language processing enables computers to understand text
Word frequency analysis is a fundamental text mining technique
Python libraries like NLTK and spaCy are popular for text analysis
Text mining extracts useful information from unstructured text data
Sentiment analysis determines if text is positive negative or neutral
"""

full_text = sample_text + extra_text
print(f"Sample text loaded. Length: {len(full_text)} characters\n")


# ============================================================
# STEP 2: TEXT PREPROCESSING
# ============================================================
print("--- STEP 2: Text Preprocessing ---")

def preprocess_text(text):
    """Clean and prepare text for analysis"""
    # Step 1: Lowercase
    text = text.lower()
    print("1. Converted to lowercase")

    # Step 2: Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    print("2. Removed punctuation")

    # Step 3: Remove numbers
    text = re.sub(r'\d+', '', text)
    print("3. Removed numbers")

    # Step 4: Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    print("4. Removed extra whitespace")

    # Step 5: Split into words (tokenize)
    words = text.split()
    print(f"5. Tokenized into {len(words)} words")

    return words

words = preprocess_text(full_text)
print(f"\nFirst 20 words after preprocessing:\n{words[:20]}")


# ============================================================
# STEP 3: REMOVE STOP WORDS
# Stop words = common words like "the", "a", "is" that don't carry meaning
# ============================================================
print("\n--- STEP 3: Remove Stop Words ---")

# Common English stop words
stop_words = set([
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
    'for', 'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were',
    'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
    'will', 'would', 'could', 'should', 'may', 'might', 'shall',
    'this', 'that', 'these', 'those', 'it', 'its', 'we', 'us', 'our',
    'i', 'me', 'my', 'you', 'your', 'he', 'she', 'him', 'her', 'his',
    'they', 'them', 'their', 'not', 'no', 'there', 'what', 'so',
    'if', 'up', 'out', 'as', 'more', 'also', 'than', 'tis', 'ay'
])

# Remove stop words
filtered_words = [word for word in words if word not in stop_words and len(word) > 1]

print(f"Words before removing stop words: {len(words)}")
print(f"Words after removing stop words : {len(filtered_words)}")
print(f"Removed {len(words) - len(filtered_words)} stop words")


# ============================================================
# STEP 4: WORD COUNT / FREQUENCY ANALYSIS
# ============================================================
print("\n--- STEP 4: Word Frequency Analysis ---")

# Count word frequencies
word_freq = Counter(filtered_words)

# Top 20 most common words
top_20 = word_freq.most_common(20)
print("\nTop 20 Most Frequent Words:")
print(f"{'Rank':<6} {'Word':<20} {'Count':<10} {'Bar'}")
print("-" * 50)
for rank, (word, count) in enumerate(top_20, 1):
    bar = "█" * count
    print(f"{rank:<6} {word:<20} {count:<10} {bar}")

# Create a DataFrame for better display
freq_df = pd.DataFrame(top_20, columns=['Word', 'Count'])
freq_df['Percentage'] = (freq_df['Count'] / len(filtered_words) * 100).round(2)
print(f"\nTop 10 Word Frequency Table:")
print(freq_df.head(10).to_string(index=False))

# Some statistics
print(f"\nText Statistics:")
print(f"  Total words            : {len(words)}")
print(f"  Unique words           : {len(set(words))}")
print(f"  Words after filtering  : {len(filtered_words)}")
print(f"  Unique filtered words  : {len(word_freq)}")
print(f"  Most common word       : '{top_20[0][0]}' ({top_20[0][1]} times)")
print(f"  Average word length    : {sum(len(w) for w in filtered_words)/len(filtered_words):.2f} characters")

# Word length distribution
word_lengths = [len(word) for word in filtered_words]
length_count = Counter(word_lengths)
print(f"\nWord Length Distribution:")
for length in sorted(length_count.keys()):
    if length <= 12:
        bar = "▓" * length_count[length]
        print(f"  {length} letters: {length_count[length]:3d} words  {bar}")


# ============================================================
# STEP 5: VISUALIZE WORD FREQUENCIES
# ============================================================
print("\n--- STEP 5: Visualizations ---")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Text Analysis - Word Frequency Analysis", fontsize=15)

# Plot 1: Horizontal bar chart of top 15 words
top_15 = word_freq.most_common(15)
words_list = [w[0] for w in top_15][::-1]  # Reverse for bottom-to-top
counts_list = [w[1] for w in top_15][::-1]
colors = plt.cm.viridis([i/15 for i in range(15)])

axes[0, 0].barh(words_list, counts_list, color=colors)
axes[0, 0].set_title("Top 15 Most Frequent Words")
axes[0, 0].set_xlabel("Frequency")
for i, (count, word) in enumerate(zip(counts_list, words_list)):
    axes[0, 0].text(count + 0.1, i, str(count), va='center', fontsize=9)

# Plot 2: Pie chart of top 8 words + Others
top_8 = dict(word_freq.most_common(8))
other_count = len(filtered_words) - sum(top_8.values())
pie_data = list(top_8.values()) + [other_count]
pie_labels = list(top_8.keys()) + ['Others']
axes[0, 1].pie(pie_data, labels=pie_labels, autopct='%1.1f%%',
               startangle=90, pctdistance=0.8)
axes[0, 1].set_title("Word Share - Top 8 vs Others")

# Plot 3: Word length distribution
max_len = 12
len_counts = [length_count.get(i, 0) for i in range(1, max_len + 1)]
axes[1, 0].bar(range(1, max_len + 1), len_counts, color='coral', edgecolor='black')
axes[1, 0].set_title("Word Length Distribution")
axes[1, 0].set_xlabel("Word Length (characters)")
axes[1, 0].set_ylabel("Number of Words")
axes[1, 0].set_xticks(range(1, max_len + 1))

# Plot 4: Frequency distribution (Zipf's Law)
all_freqs = sorted(word_freq.values(), reverse=True)[:50]
axes[1, 1].plot(range(1, len(all_freqs) + 1), all_freqs,
                'b-o', markersize=4, alpha=0.7)
axes[1, 1].set_title("Word Frequency Rank (Zipf's Law)")
axes[1, 1].set_xlabel("Rank")
axes[1, 1].set_ylabel("Frequency")
axes[1, 1].set_yscale('log')
axes[1, 1].set_xscale('log')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('text_analysis_wordcount.png', dpi=100)
plt.show()

# ============================================================
# STEP 6: WORD CLOUD (if wordcloud is installed)
# ============================================================
print("\n--- STEP 6: Word Cloud ---")
try:
    from wordcloud import WordCloud

    # Create word cloud from frequency dictionary
    wordcloud = WordCloud(
        width=800, height=400,
        background_color='white',
        max_words=100,
        colormap='viridis'
    ).generate_from_frequencies(word_freq)

    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title("Word Cloud of Text Analysis", fontsize=16)
    plt.tight_layout()
    plt.savefig('wordcloud.png', dpi=100)
    plt.show()
    print("✅ Word cloud created!")

except ImportError:
    print("⚠️ wordcloud not installed. Run: pip install wordcloud")
    print("   Text frequency data available in word_freq variable")

# ============================================================
# STEP 7: SENTENCE-LEVEL ANALYSIS
# ============================================================
print("\n--- STEP 7: Sentence-Level Analysis ---")

# Split text into sentences
sentences = [s.strip() for s in full_text.split('\n') if s.strip()]
word_counts_per_sentence = [len(s.split()) for s in sentences]

print(f"Total sentences (lines): {len(sentences)}")
print(f"Average words per sentence: {sum(word_counts_per_sentence)/len(word_counts_per_sentence):.1f}")
print(f"Longest sentence: {max(word_counts_per_sentence)} words")
print(f"Shortest sentence: {min(word_counts_per_sentence)} words")

print("\nSentence word counts:")
for i, (sent, count) in enumerate(zip(sentences[:5], word_counts_per_sentence[:5])):
    print(f"  Sentence {i+1} ({count} words): '{sent[:50]}...'")

print("\n✅ Text Analysis Word Count - COMPLETE!")
print("Saved: text_analysis_wordcount.png")
