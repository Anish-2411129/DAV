# ============================================================
# TEXT ANALYSIS - WORD COUNT IN R
# Beginner-friendly text analysis
# ============================================================

# Install if needed:
# install.packages(c("tm", "wordcloud", "ggplot2", "dplyr", "stringr"))

library(tm)          # Text mining
library(ggplot2)     # Visualization
library(dplyr)       # Data manipulation
library(stringr)     # String operations

cat("============================================================\n")
cat("  TEXT ANALYSIS - WORD COUNT IN R\n")
cat("============================================================\n")


# ============================================================
# STEP 1: SAMPLE TEXT
# ============================================================
cat("\n--- STEP 1: Load Sample Text ---\n")

sample_text <- "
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
"

extra_text <- "
R is a statistical programming language used for data analysis
Machine learning and artificial intelligence are growing fields
Data science helps businesses make better decisions
Natural language processing enables computers to understand text
Word frequency analysis is a fundamental text mining technique
R packages like tm and quanteda are popular for text analysis
Text mining extracts useful information from unstructured text data
Sentiment analysis determines if text is positive negative or neutral
"

full_text <- paste(sample_text, extra_text)
cat(sprintf("Text loaded. Character count: %d\n", nchar(full_text)))


# ============================================================
# STEP 2: PREPROCESS TEXT
# ============================================================
cat("\n--- STEP 2: Text Preprocessing ---\n")

# Function to clean text step by step
preprocess_text <- function(text) {
  # Step 1: Convert to lowercase
  text <- tolower(text)
  cat("1. Converted to lowercase\n")

  # Step 2: Remove punctuation
  text <- gsub("[[:punct:]]", " ", text)
  cat("2. Removed punctuation\n")

  # Step 3: Remove numbers
  text <- gsub("[[:digit:]]", " ", text)
  cat("3. Removed numbers\n")

  # Step 4: Remove extra whitespace
  text <- gsub("\\s+", " ", text)
  text <- trimws(text)
  cat("4. Removed extra whitespace\n")

  return(text)
}

clean_text <- preprocess_text(full_text)

# Tokenize: Split into individual words
words_all <- unlist(strsplit(clean_text, " "))
words_all <- words_all[nchar(words_all) > 0]  # Remove empty strings
cat(sprintf("5. Tokenized into %d words\n", length(words_all)))
cat(sprintf("\nFirst 20 words: %s\n", paste(words_all[1:20], collapse = ", ")))


# ============================================================
# STEP 3: REMOVE STOP WORDS
# ============================================================
cat("\n--- STEP 3: Remove Stop Words ---\n")

# Define stop words
stop_words <- c("a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
                "for", "of", "with", "by", "from", "is", "are", "was", "were",
                "be", "been", "being", "have", "has", "had", "do", "does", "did",
                "will", "would", "could", "should", "may", "might", "shall",
                "this", "that", "these", "those", "it", "its", "we", "us", "our",
                "i", "me", "my", "you", "your", "he", "she", "him", "her", "his",
                "they", "them", "their", "not", "no", "there", "what", "so",
                "if", "up", "out", "as", "more", "also", "than", "tis", "ay")

# Filter out stop words
filtered_words <- words_all[!words_all %in% stop_words & nchar(words_all) > 1]

cat(sprintf("Words before removing stop words: %d\n", length(words_all)))
cat(sprintf("Words after removing stop words : %d\n", length(filtered_words)))
cat(sprintf("Removed %d stop words\n", length(words_all) - length(filtered_words)))


# ============================================================
# STEP 4: WORD FREQUENCY ANALYSIS
# ============================================================
cat("\n--- STEP 4: Word Frequency Analysis ---\n")

# Count frequencies
word_freq <- sort(table(filtered_words), decreasing = TRUE)
freq_df <- data.frame(
  Word  = names(word_freq),
  Count = as.integer(word_freq),
  stringsAsFactors = FALSE
)
freq_df$Percentage <- round(freq_df$Count / length(filtered_words) * 100, 2)

# Show top 20
cat("\nTop 20 Most Frequent Words:\n")
cat(sprintf("%-5s %-20s %-8s %s\n", "Rank", "Word", "Count", "Bar"))
cat(strrep("-", 55), "\n")
for (i in 1:min(20, nrow(freq_df))) {
  bar <- strrep("█", freq_df$Count[i])
  cat(sprintf("%-5d %-20s %-8d %s\n", i, freq_df$Word[i], freq_df$Count[i], bar))
}

# Statistics
cat("\nText Statistics:\n")
cat(sprintf("  Total words            : %d\n", length(words_all)))
cat(sprintf("  Unique words           : %d\n", length(unique(words_all))))
cat(sprintf("  Filtered words         : %d\n", length(filtered_words)))
cat(sprintf("  Unique filtered words  : %d\n", length(word_freq)))
cat(sprintf("  Most common word       : '%s' (%d times)\n",
            freq_df$Word[1], freq_df$Count[1]))
cat(sprintf("  Avg word length        : %.2f characters\n",
            mean(nchar(filtered_words))))

# Word length distribution
word_lengths <- nchar(filtered_words)
length_table <- table(word_lengths)
cat("\nWord Length Distribution:\n")
for (len in sort(as.integer(names(length_table)))) {
  if (len <= 12) {
    count <- length_table[as.character(len)]
    bar <- strrep("▓", min(count, 30))
    cat(sprintf("  %2d letters: %3d words  %s\n", len, count, bar))
  }
}


# ============================================================
# STEP 5: VISUALIZATIONS
# ============================================================
cat("\n--- STEP 5: Visualizations ---\n")

par(mfrow = c(2, 2), mar = c(5, 5, 3, 1))

# Plot 1: Horizontal bar chart
top15 <- head(freq_df, 15)
top15_rev <- top15[nrow(top15):1, ]  # Reverse for horizontal plot
barplot(top15_rev$Count,
        names.arg = top15_rev$Word,
        horiz = TRUE,
        main = "Top 15 Most Frequent Words",
        xlab = "Frequency",
        col = colorRampPalette(c("lightblue", "steelblue"))(15),
        las = 1)

# Plot 2: Pie chart of top 8 + Others
top8 <- head(freq_df, 8)
other_count <- length(filtered_words) - sum(top8$Count)
pie_data   <- c(top8$Count, other_count)
pie_labels <- c(top8$Word, "Others")
pie(pie_data, labels = pie_labels,
    main = "Word Share - Top 8 vs Others",
    col = rainbow(length(pie_data)),
    cex = 0.8)

# Plot 3: Word length distribution
barplot(length_table[as.integer(names(length_table)) <= 12],
        main = "Word Length Distribution",
        xlab = "Word Length (characters)",
        ylab = "Number of Words",
        col = "coral")

# Plot 4: Cumulative frequency (Zipf's Law)
top50_counts <- head(freq_df$Count, 50)
plot(1:length(top50_counts), top50_counts,
     type = "l", col = "purple", lwd = 2,
     main = "Word Frequency Rank (Zipf's Law)",
     xlab = "Rank", ylab = "Frequency",
     log = "xy")
points(1:length(top50_counts), top50_counts,
       pch = 19, cex = 0.7, col = "purple")
grid()

cat("✅ Step 5: Visualizations created\n")


# ============================================================
# STEP 6: WORD CLOUD
# ============================================================
cat("\n--- STEP 6: Word Cloud ---\n")

tryCatch({
  library(wordcloud)

  # Set colors
  pal <- brewer.pal(8, "Dark2")

  wordcloud(words = freq_df$Word,
            freq = freq_df$Count,
            min.freq = 1,
            max.words = 80,
            random.order = FALSE,
            rot.per = 0.35,
            colors = pal,
            scale = c(4, 0.5))
  title("Word Cloud - Text Analysis")
  cat("✅ Word Cloud created!\n")

}, error = function(e) {
  cat("⚠️ wordcloud package not installed.\n")
  cat("   Run: install.packages('wordcloud')\n")
})


# ============================================================
# STEP 7: USING tm PACKAGE FOR ADVANCED TEXT MINING
# ============================================================
cat("\n--- STEP 7: tm Package - Document Term Matrix ---\n")

# Create a text corpus (collection of documents)
docs <- VCorpus(VectorSource(c(sample_text, extra_text)))

# Preprocess using tm functions
docs <- tm_map(docs, content_transformer(tolower))
docs <- tm_map(docs, removePunctuation)
docs <- tm_map(docs, removeNumbers)
docs <- tm_map(docs, removeWords, stopwords("english"))
docs <- tm_map(docs, stripWhitespace)

cat("Corpus created with", length(docs), "documents\n")

# Create Document-Term Matrix (rows=documents, cols=words)
dtm <- DocumentTermMatrix(docs)
cat(sprintf("Document-Term Matrix: %d documents × %d terms\n",
            nrow(dtm), ncol(dtm)))

# Convert to matrix and show top terms
dtm_matrix <- as.matrix(dtm)
col_sums <- sort(colSums(dtm_matrix), decreasing = TRUE)

cat("\nTop 15 terms from tm Document-Term Matrix:\n")
print(head(col_sums, 15))

# Find frequently occurring terms (appear at least 2 times)
freq_terms <- findFreqTerms(dtm, lowfreq = 2)
cat(sprintf("\nTerms appearing 2+ times: %d\n", length(freq_terms)))
cat("These terms:", paste(head(freq_terms, 15), collapse = ", "), "...\n")

# Find associations (words that appear together)
if ("sleep" %in% colnames(dtm_matrix)) {
  associations <- findAssocs(dtm, "sleep", corlimit = 0.5)
  cat("\nWords associated with 'sleep' (correlation > 0.5):\n")
  print(associations)
}

cat("\n✅ Text Analysis Word Count - COMPLETE!\n")
