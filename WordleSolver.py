import math
import subprocess
import sys
import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

Tree_File = 'wordle_tree.pkl'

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

    if guess in curr_words_list:
        bonus = 1.0 / math.log2(len(curr_words_list) + 1)
        return entropy + bonus

    return entropy
def find_best_word(curr_words_list, depth):
     # --- PHASE 1: EXPLORATION (More than 12 words left) ---
        if len(curr_words_list) > 12:
            best_guess = None
            max_gain = -1

            for word in curr_words_list:
                gain = calculate_entropy(word, curr_words_list)

                # FIX 1: Only penalize double letters on the VERY first turn.
                # Changing depth < 3 to depth < 1 lets it guess "MOMMY" or "SASSY" earlier.
                if depth < 2:
                    unique_letters = len(set(word))
                    score = gain * (unique_letters / 5)
                else:
                    score = gain

                # FIX 2: The Entropy Tie-Breaker
                # If a word is a clear mathematical winner, take it.
                if score > max_gain + 0.05:
                    max_gain = score
                    best_guess = word
                # If the score is a near-tie (within 0.05 bits), use "human logic"
                elif abs(score - max_gain) <= 0.05:
                    # If the new word is a common answer and the current best isn't, swap them!
                    if word in answer_words and best_guess not in answer_words:
                        max_gain = score
                        best_guess = word

        # --- PHASE 2: NARROWING DOWN (4 to 12 words left) ---
        else:
            min_max_bucket = float('inf')
            best_candidates = []

            for word in curr_words_list:
                counts = Counter([tuple(get_pattern(word, w)) for w in curr_words_list])
                max_count = max(counts.values())

                if max_count < min_max_bucket:
                    min_max_bucket = max_count
                    best_candidates = [word]  # Reset list with the new best
                elif max_count == min_max_bucket:
                    best_candidates.append(word)  # Add to the tie

            # FIX 3: The Minimax Tie-Breaker
            # Out of all the words that have the safest "worst-case scenario,"
            # pick the one that is actually a common Wordle answer.
            best_guess = best_candidates[0]
            for candidate in best_candidates:
                if candidate in answer_words:
                    best_guess = candidate
                    break

        # --- PHASE 3: THE ENDGAME (3 or fewer words left) ---
        if len(curr_words_list) <= 3:
            # Stop doing math. Just pick a valid answer to win the game.
            for w in curr_words_list:
                if w in answer_words:
                    return w
            return curr_words_list[0]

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

def build_tree(curr_words_list, depth=0, max_depth=5):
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
        node.children[pattern] = build_tree(sub_list, depth=depth+1, max_depth=max_depth)

    return node

def save_tree(root_node, filename=Tree_File):
    print(f"Saving tree to {filename}...")
    with open(filename, 'wb') as f:
        pickle.dump(root_node, f)

def load_tree(filename=Tree_File):
    if os.path.exists(filename):
        print(f"Loading tree from {filename}...")
        with open(filename, 'rb') as f:
            return pickle.load(f)
    return None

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

def test_module(initial_guess, words, answers):
    print("Building the strategy tree starting with 'salet'...")
    root = Node(initial_guess, words,0)

    first_level_buckets = {}
    for word in words:
        if word == initial_guess: continue
        pattern = get_pattern(initial_guess, word)
        first_level_buckets.setdefault(pattern, []).append(word)

    for pattern, words in first_level_buckets.items():
        root.children[pattern] = build_tree(words, depth=1)

    print(f"Testing {len(answers)} words...")
    efficiency = []
    accuracy = 0
    failed_words = []

    for secret in answers:
        curr = root
        turns = 1
        while turns <= 6:  # Explicitly check turn count
            print(curr.guess)
            if curr.guess == secret:
                accuracy += 1
                break

            pattern = get_pattern(curr.guess, secret)
            if pattern in curr.children:
                curr = curr.children[pattern]
                turns += 1
            else:
                turns = 7
                break

        if turns > 6 or curr.guess != secret:
            turns = 7
            failed_words.append(secret)

        efficiency.append(turns)
        print(f"Answer was {secret} in {turns} turns.")

    capped_efficiency = [min(t, 7) for t in efficiency]

    counts = Counter(capped_efficiency)

    labels = ['1', '2', '3', '4', '5', '6', 'Fail']
    values = [counts.get(i, 0) for i in range(1, 8)]

    print(f"Average Turns: {sum(efficiency)/len(efficiency):.2f}")

    print(f"Accuracy: {accuracy/len(answers):.4f}")

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values, color=['#6aaa64']*6 + ['#c9b458']) # Green for wins, Yellow for 7+

    plt.title("Wordle Solver Performance (Hard Mode)", fontsize=14)
    plt.xlabel("Number of Turns", fontsize=12)
    plt.ylabel("Number of Games", fontsize=12)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, yval, ha='center', va='bottom')

    plt.show()

    return failed_words, root

def test_with_unknown_words(root_node):
    answer = None

    def get_guess():
        pattern = []

        print("Enter the result of your guess (0 for gray, 1 for yellow, 2 for green):")
        print("Answer should be of the form 00000 for example.")

        inp = input()

        for i in range(5):
            pattern.append(int(inp[i]))
        return tuple(pattern)

    curr = root_node
    turns = 1
    while turns <= 6:  # Explicitly check turn count
        print(f"Make this guess: {curr.guess}")

        pattern = get_guess()

        if pattern == (2,2,2,2,2):
            print("Game Over!")
            answer = curr.guess
            print(answer)
            break

        if pattern in curr.children:
            curr = curr.children[pattern]
            turns += 1
        else:
            print("Something went wrong! Pattern not in tree.")
            break

    return answer

def update_word_list(target_word, file_path):
    try:
        with open(file_path, 'r') as file:
            words = {line.strip().lower() for line in file}
    except FileNotFoundError:
        words = set()

    if target_word.lower() not in words:
        with open(file_path, 'a') as file:
            file.write('\n'+target_word.upper())
        print(f'{target_word.lower()} has been added to {file_path}')

        try:
            subprocess.run(["git", "add", file_path], check=True)

            commit_message = f"Auto-Update: Added {target_word.upper()} to {file_path}"
            subprocess.run(["git", "commit", "-m", commit_message], check=True)

            subprocess.run(["git", "push", "origin", "main"], check=True)

            print("Changes committed and pushed to GitHub successfully.")

        except subprocess.CalledProcessError as e:
            print(f"Git error: {e}")

    else:
        print(f'{target_word.lower()} was already in {file_path}')

if __name__ == '__main__':
    root = load_tree()

    if root is None:
        failed_words, root = test_module("salet", all_words_start, answer_words)
        save_tree(root)

    print("\n--- Wordle Solver ---")
    print("1. Play Live Game")
    print("2. Run Full Test/Benchmark")
    print("3. Exit")

    choice = input("Select an option: ")

    if choice == '1':
        answer = test_with_unknown_words(root)
        if answer:
            update_word_list(answer, 'past-answers.txt')
    elif choice == '2':
        # If you want to re-run the benchmark visualization
        failed_words, root = test_module("salet", all_words_start, answer_words)

        print(len(failed_words))
        for word in failed_words:
            print(word)
    else:
        sys.exit()