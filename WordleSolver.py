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

    return result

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

    node = Node(best_guess, curr_words_list, depth)

    buckets = {}

    for word in curr_words_list:
        pattern = tuple(get_pattern(best_guess, word))
        if pattern not in buckets:
            buckets[pattern] = []
        buckets[pattern].append(word)

    for pattern, sub_word_list in buckets.items():
        if pattern == (2, 2, 2, 2, 2):
            continue

        node.children[pattern] = build_tree(sub_word_list, answer_words_list, depth+1)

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

accuracy = []
efficiency = []
curr_test = 0

for i in range(len(answer_words)):
    curr_test += 1
    num_tests = len(answer_words)

    print(f"Testing {curr_test} / {num_tests}")

    all_words = all_words_start.copy()
    first_guess = "trace"
    pattern = get_pattern(first_guess, answer_words[i])
    all_words = reduce_valid_guesses(all_words, first_guess, pattern)
    root = build_tree(all_words, answer_words, 1)

    if first_guess == answer_words[i]:
        accuracy.append(1)
        efficiency.append(1)
        print(f"Solved! The word was {i} in 1 turns.")

    print(f"Turn 1: Guessing {first_guess}")

    correct, turns = solve_with_tree(root, answer_words[i])
    accuracy.append(correct)
    efficiency.append(turns)

total_accuracy = sum(accuracy) / len(accuracy)
total_efficiency = sum(efficiency) / len(efficiency)

print(f"Accuracy: {total_accuracy}")
print(f"Efficiency: {total_efficiency}")

counts = Counter(efficiency)
for turn in range(1,8):
    amount = counts.get(turn,0)
    print(f"Solved in {turn}: {amount}")

turns = list(range(1,8))
amounts = [counts.get(turn,0) for turn in turns]

plt.bar(turns, amounts, alpha=0.8)
plt.title('Wordle Solver: Distribution of Turns', fontsize=14)
plt.xlabel('Number of Turns', fontsize=12)
plt.ylabel('Frequency (Number of Games)', fontsize=12)
plt.xticks(turns)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()
