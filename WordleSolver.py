import math
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

word_list = pd.read_csv('valid-wordle-words.txt', header=None)
all_words_start = word_list[0].str.strip().str.lower().tolist()

answer_list = pd.read_csv('past-answers.txt', header=None)
answer_words = answer_list[0].str.strip().str.lower().tolist()

def get_pattern(guess, secret):
    result = [0] * 5
    secret_list = list(secret)
    guess_list = list(guess)

    # First pass: Find Green (Correct)
    for i in range(5):
        if guess_list[i] == secret_list[i]:
            result[i] = 2
            secret_list[i] = None  # Mark as used
            guess_list[i] = None

    # Second pass: Find Yellow (Present)
    for i in range(5):
        if guess_list[i] and guess_list[i] in secret_list:
            result[i] = 1
            secret_list[secret_list.index(guess_list[i])] = None

    return tuple(result)

def is_consistent(candidate, last_guess, pattern):
    return get_pattern(last_guess, candidate) == pattern

def reduce_valid_guesses(valid_words_list, last_guess, pattern):
    return [word for word in valid_words_list if is_consistent(word, last_guess, pattern)]

def calculate_entropy(guess, curr_words_list):
    patterns = [tuple(get_pattern(guess, word)) for word in curr_words_list]

    counts = Counter(patterns)
    total = len(curr_words_list)

    entropy = 0
    for pattern in counts.values():
        p = pattern / total
        entropy += p * math.log2(1/p)

    if guess in answer_list:
        return entropy+0.1

    return entropy

def calculate_information_gain(guess, curr_words_list):
    entropy_before = math.log2(len(curr_words_list))

    entropy_after = calculate_entropy(guess, curr_words_list)

    return entropy_before - entropy_after

def find_best_word(curr_words_list, depth):
    if len(curr_words_list) > 12:
        best_guess = None
        max_gain = -1

        for word in curr_words_list:
            gain = calculate_information_gain(word, curr_words_list)

            if depth <=4:
                unique_letters = len(set(word))
                score = gain * ((unique_letters / 5)**2)
            else:
                score=gain

            if score > max_gain:
                max_gain = score
                best_guess = word

    else:
        best_guess = None
        min_max_bucket = float('inf')

        for word in curr_words_list:
            counts = Counter([tuple(get_pattern(word, w)) for w in curr_words_list])
            max_count = max(counts.values())

            if max_count < min_max_bucket:
                min_max_bucket = max_count
                best_guess = word

    if len(curr_words_list) > 3 and len(curr_words_list) < 10:
        diff_letters = "".join(["".join(set(w)) for w in curr_words_list])

        return max(curr_words_list, key=lambda w: len(set(w) & set(diff_letters)))

    return best_guess

class Node:
    def __init__(self, guess, words, depth):
        self.guess = guess
        self.word_list = words
        self.depth = depth
        self.children = {}
        self.is_leaf = len(words) == 1

    def __repr__(self):
        return f"Node(Guess: {self.guess}, Number of Possibilities: {len(self.word_list)}, Depth: {self.depth})"

def build_tree(curr_words_list, answer_words_list, depth=0, max_depth=5):
    if len(curr_words_list) == 1:
        return Node(curr_words_list[0], curr_words_list, depth)

    if depth >= max_depth:
        return Node(curr_words_list[0], curr_words_list, depth)

    best_guess = find_best_word(curr_words_list, depth)

    node = Node(best_guess,curr_words_list, depth)

    buckets = {}

    for word in curr_words_list:
        if word == best_guess: continue

        pattern = get_pattern(best_guess, word)

        buckets.setdefault(pattern, []).append(word)

    for pattern, sub_list in buckets.items():
        node.children[pattern] = build_tree(sub_list, depth+1)

    return node


def solve_with_tree(root_node, secret_word):
    current_node = root_node
    turns = 2

    while current_node.guess != secret_word:
        print(f"Turn {turns}: Guessing {current_node.guess}")

        # Get the pattern the "real" game gives us
        pattern = tuple(get_pattern(current_node.guess, secret_word))

        # Move to the child node corresponding to that pattern
        if pattern in current_node.children:
            current_node = current_node.children[pattern]
            turns += 1
        else:
            print("Something went wrong! Pattern not in tree.")
            break

    if current_node.guess == secret_word:
        print(f"Solved! The word was {current_node.guess} in {turns} turns.")
        return 1, turns
    else:
        print(f"Unsuccessful, the word was {secret_word}.")
        return 0, 7

curr_test = 0

print("Building the strategy tree starting with 'trace'...")
initial_guess = "trace"
root = Node(initial_guess, "trace",0)

first_level_buckets = {}
for word in all_words_start:
    if word == initial_guess: continue
    pattern = get_pattern(initial_guess, word)
    first_level_buckets.setdefault(pattern, []).append(word)

for pattern, words in first_level_buckets.items():
    root.children[pattern] = build_tree(words,answer_words, depth=1)

print(f"Testing {len(answer_words)} words...")
efficiency = []

for secret in answer_words:
    curr = root
    turns = 1
    while curr.guess != secret:
        pattern = get_pattern(curr.guess, secret)
        if pattern in curr.children:
            curr = curr.children[pattern]
            turns += 1
        else:
            turns = 7 # Failed to find
            break
    efficiency.append(turns)

capped_efficiency = [min(t, 7) for t in efficiency]

counts = Counter(capped_efficiency)

labels = ['1', '2', '3', '4', '5', '6', 'Fail']
values = [counts.get(i, 0) for i in range(1, 8)]

print(f"Average Turns: {sum(efficiency)/len(efficiency):.2f}")

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, values, color=['#6aaa64']*6 + ['#c9b458']) # Green for wins, Yellow for 7+

plt.title("Wordle Solver Performance (Hard Mode)", fontsize=14)
plt.xlabel("Number of Turns", fontsize=12)
plt.ylabel("Number of Games", fontsize=12)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1, yval, ha='center', va='bottom')

plt.show()