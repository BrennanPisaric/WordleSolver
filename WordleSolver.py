import math
import subprocess
import sys
import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

# File to store the pre-calculated decision tree to save time on future runs
Tree_File = 'wordle_tree.pkl'

# Load the dictionary of all valid 5-letter words
word_list = pd.read_csv('valid-wordle-words.txt', header=None)
all_words_start = word_list[0].str.strip().str.lower().tolist()

# Load the subset of words that have historically been Wordle answers
answer_list = pd.read_csv('past-answers.txt', header=None)
answer_words = answer_list[0].str.strip().str.lower().tolist()


def get_pattern(guess, secret):
    """
    Simulates Wordle feedback logic.
    0 = Gray (Not in word)
    1 = Yellow (In word, wrong spot)
    2 = Green (Correct spot)
    """
    result = [0] * 5
    secret_list = list(secret)
    guess_list = list(guess)

    # First pass: Identify Green (Correct) letters
    for i in range(5):
        if guess_list[i] == secret_list[i]:
            result[i] = 2
            secret_list[i] = None  # Remove from consideration for yellow pass
            guess_list[i] = None

    # Second pass: Identify Yellow (Present but misplaced) letters
    for i in range(5):
        if guess_list[i] and guess_list[i] in secret_list:
            result[i] = 1
            secret_list[secret_list.index(guess_list[i])] = None

    return tuple(result)


def is_consistent(candidate, last_guess, pattern):
    """Checks if a word is still a valid possibility given a previous guess and its feedback."""
    return get_pattern(last_guess, candidate) == pattern


def reduce_valid_guesses(valid_words_list, last_guess, pattern):
    """Filters the word list to only include words that match the feedback received."""
    return [word for word in valid_words_list if is_consistent(word, last_guess, pattern)]


def calculate_entropy(guess, curr_words_list):
    """
    Calculates the 'Expected Information Gain' for a guess.
    Entropy measures how much a guess will narrow down the remaining possibilities on average.
    """
    patterns = [tuple(get_pattern(guess, word)) for word in curr_words_list]
    counts = Counter(patterns)
    total = len(curr_words_list)

    entropy = 0
    for pattern in counts.values():
        p = pattern / total
        # Formula: E = Σ p * log2(1/p)
        entropy += p * math.log2(1 / p)

    return entropy


def find_best_word(curr_words_list, depth):
    """Decides which word to guess next based on the game state."""

    # --- PHASE 1: EXPLORATION ---
    # Use Entropy to find the word that splits the remaining list into the smallest possible groups.
    if len(curr_words_list) > 12:
        best_guess = None
        max_gain = -1

        for word in curr_words_list:
            gain = calculate_entropy(word, curr_words_list)

            # Heuristic: Favor words with unique letters in the first turn to gather info.
            if depth < 2:
                unique_letters = len(set(word))
                score = gain * (unique_letters / 5)
            else:
                score = gain

            # Entropy Tie-Breaker: If scores are close, pick a word likely to be an actual answer.
            if score > max_gain + 0.05:
                max_gain = score
                best_guess = word
            elif abs(score - max_gain) <= 0.05:
                if word in answer_words and best_guess not in answer_words:
                    max_gain = score
                    best_guess = word

    # --- PHASE 2: NARROWING DOWN ---
    # Use Minimax logic: Pick the word that minimizes the worst-case scenario.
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

        # Minimax Tie-Breaker: Prefer common answers.
        best_guess = best_candidates[0]
        for candidate in best_candidates:
            if candidate in answer_words:
                best_guess = candidate
                break

    # --- PHASE 3: THE ENDGAME (Tiny pool) ---
    # If only a few words are left, prioritize a word that could actually be the answer.
    if len(curr_words_list) <= 3:
        for w in curr_words_list:
            if w in answer_words:
                return w
        return curr_words_list[0]

    return best_guess


class Node:
    """A single step in the strategy tree representing a guess and its resulting branches."""
    def __init__(self, guess, words, depth):
        self.guess = guess
        self.word_list = words
        self.depth = depth
        self.children = {} # Maps feedback patterns (e.g. (2,0,1,0,0)) to next Nodes
        self.is_leaf = len(words) == 1

    def __repr__(self):
        return f"Node(Guess: {self.guess}, Number of Possibilities: {len(self.word_list)}, Depth: {self.depth})"


def build_tree(curr_words_list, depth=0, max_depth=5):
    """Recursively builds the entire optimal strategy tree."""
    if len(curr_words_list) == 1:
        return Node(curr_words_list[0], curr_words_list, depth)

    if depth >= max_depth:
        return Node(curr_words_list[0], curr_words_list, depth)

    best_guess = find_best_word(curr_words_list, depth)
    node = Node(best_guess, curr_words_list, depth)

    # Group remaining words into 'buckets' based on the pattern they would return
    buckets = {}
    for word in curr_words_list:
        if word == best_guess: continue

        pattern = get_pattern(best_guess, word)

        buckets.setdefault(pattern, []).append(word)

    # For every possible pattern, build the next level of the tree
    for pattern, sub_list in buckets.items():
        node.children[pattern] = build_tree(sub_list, depth=depth + 1, max_depth=max_depth)

    return node

def save_tree(root_node, filename=Tree_File):
    """Serializes the tree object to a file."""
    print(f"Saving tree to {filename}...")
    with open(filename, 'wb') as f:
        pickle.dump(root_node, f)

def load_tree(filename=Tree_File):
    """Loads the pre-calculated tree from a file."""
    if os.path.exists(filename):
        print(f"Loading tree from {filename}...")
        with open(filename, 'rb') as f:
            return pickle.load(f)
    return None


def solve_with_tree(root_node, secret_word):
    """
    Simulates a game of Wordle using a pre-built decision tree.
    Instead of calculating entropy on the fly, it follows the 'branches'
    of the tree based on the feedback received.
    """

    # Start at the top of the tree
    current_node = root_node

    # We start tracking at Turn 2 because the 'root_node' already contains the first guess
    turns = 2

    # Loop until the computer's current guess matches the hidden secret word
    while current_node.guess != secret_word:
        print(f"Turn {turns}: Guessing {current_node.guess}")

        # 1. Compare the current guess against the secret word to get the 0/1/2 pattern
        pattern = tuple(get_pattern(current_node.guess, secret_word))

        # 2. Look at the current node's children to see where that specific pattern leads
        if pattern in current_node.children:
            # Move down the tree to the next optimal guess
            current_node = current_node.children[pattern]
            turns += 1
        else:
            # If the pattern isn't in the tree, the word wasn't in the original dictionary
            print("Something went wrong! Pattern not in tree.")
            break

    # Final check: Did we find the word or exhaust the tree?
    if current_node.guess == secret_word:
        print(f"Solved! The word was {current_node.guess} in {turns} turns.")
        return 1, turns
    else:
        print(f"Unsuccessful, the word was {secret_word}.")
        return 0, 7


def test_module(initial_guess, words, answers):
    """Runs a full simulation against all known answers to test solver efficiency."""
    print("Building the strategy tree starting with 'salet'...")
    root = Node(initial_guess, words, 0)

    # Pre-split the first level to speed up the root construction
    first_level_buckets = {}
    for word in words:
        if word == initial_guess: continue
        pattern = get_pattern(initial_guess, word)
        first_level_buckets.setdefault(pattern, []).append(word)

    for pattern, words in first_level_buckets.items():
        root.children[pattern] = build_tree(words, depth=1)

    print(f"Testing {len(answers)} words...")
    # Simulate game for every answer in the database
    efficiency = []
    accuracy = 0
    failed_words = []

    for secret in answers:
        curr = root
        turns = 1
        while turns <= 6:
            print(curr.guess)
            if curr.guess == secret:
                accuracy += 1
                break

            pattern = get_pattern(curr.guess, secret)
            if pattern in curr.children:
                curr = curr.children[pattern]
                turns += 1
            else:
                turns = 7 # Failure state
                break

        if turns > 6 or curr.guess != secret:
            turns = 7
            failed_words.append(secret)

        efficiency.append(turns)
        print(f"Answer was {secret} in {turns} turns.")

    capped_efficiency = [min(t, 7) for t in efficiency]

    # Data Visualization: Plot histogram of turn counts
    counts = Counter(capped_efficiency)
    labels = ['1', '2', '3', '4', '5', '6', 'Fail']
    values = [counts.get(i, 0) for i in range(1, 8)]

    print(f"Average Turns: {sum(efficiency) / len(efficiency):.2f}")
    print(f"Accuracy: {accuracy / len(answers):.4f}")

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values, color=['#6aaa64'] * 6 + ['#c9b458'])  # Green for wins, Yellow for 7+
    plt.title("Wordle Solver Performance (Hard Mode)", fontsize=14)
    plt.xlabel("Number of Turns", fontsize=12)
    plt.ylabel("Number of Games", fontsize=12)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 1, yval, ha='center', va='bottom')

    plt.show()

    return failed_words, root


def test_with_unknown_words(root_node):
    """Interactive mode to help a human player with a live Wordle game."""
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

        if pattern == (2, 2, 2, 2, 2):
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
    """If a new word is found, adds it to the answer database and pushes to Git."""
    # (Implementation details for file handling and subprocess Git commands)
    try:
        with open(file_path, 'r') as file:
            words = {line.strip().lower() for line in file}
    except FileNotFoundError:
        words = set()

    if target_word.lower() not in words:
        with open(file_path, 'a') as file:
            file.write('\n' + target_word.upper())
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
    # Entry point: Load the tree or build it, then provide a menu.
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
