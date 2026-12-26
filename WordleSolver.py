import argparse
import math
import sys
import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from datetime import date

from sync_answers import ANSWERS_FILE, sync_answers

# File to store the pre-calculated decision tree to save time on future runs
Tree_File = 'wordle_tree.pkl'
TILE_COLORS = ('37;100', '30;103', '30;102')

# Load the dictionary of all valid 5-letter words
word_list = pd.read_csv('valid-wordle-words.txt', header=None)
all_words_start = word_list[0].str.strip().str.lower().tolist()


def load_answer_words():
    answer_list = pd.read_csv(ANSWERS_FILE, header=None)
    return answer_list[0].str.split().str[-1].str.lower().tolist()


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


def test_module(initial_guess, words, answers, verbose=False):
    """Runs a full simulation against all known answers to test solver efficiency."""
    print(f"Building the strategy tree starting with {initial_guess.upper()}...", flush=True)
    root = Node(initial_guess, words, 0)

    # Pre-split the first level to speed up the root construction
    first_level_buckets = {}
    for word in words:
        if word == initial_guess: continue
        pattern = get_pattern(initial_guess, word)
        first_level_buckets.setdefault(pattern, []).append(word)

    for pattern, words in first_level_buckets.items():
        root.children[pattern] = build_tree(words, depth=1)

    total = len(answers)
    print(f"Testing {total:,} historical answers...", flush=True)
    show_progress = sys.stdout.isatty() and not verbose
    # Simulate game for every answer in the database
    efficiency = []
    failed_words = []

    for index, secret in enumerate(answers, start=1):
        curr = root
        turns = 1
        while turns <= 6:
            if verbose:
                print(curr.guess)
            if curr.guess == secret:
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
        if verbose:
            result = f"solved on guess {turns}" if turns <= 6 else "unsolved"
            print(f"{secret.upper()} · {result}")
        elif show_progress and (index % 100 == 0 or index == total):
            print(f"\rTested {index:,} / {total:,}", end="", flush=True)

    if show_progress:
        print()

    unsolved = len(failed_words)
    solved = total - unsolved
    accuracy = solved / total if total else 0
    average = sum(efficiency) / total if total else 0
    summary = f"{solved:,} / {total:,} solved  |  {accuracy:.2%} accuracy  |  {unsolved:,} unsolved"
    print(f"\n{summary}")
    print(f"Average guesses: {average:.2f} (unsolved games count as 7)")
    if verbose and failed_words:
        print(f"Unsolved words: {', '.join(failed_words)}")

    counts = Counter(efficiency)
    labels = ['1', '2', '3', '4', '5', '6', 'Unsolved']
    values = [counts.get(i, 0) for i in range(1, 8)]

    figure, axes = plt.subplots(figsize=(8, 5), layout='constrained')
    figure.suptitle("Wordle Solver Benchmark", fontsize=16, fontweight='bold')
    axes.set_title(summary, fontsize=11, pad=12)
    bars = axes.bar(labels, values, color=['#52834d'] * 6 + ['#d1d5db'])
    bars[-1].set_hatch('///')
    bars[-1].set_edgecolor('#586272')
    axes.bar_label(bars, labels=[f"{value:,}" for value in values], padding=4)
    axes.set(xlabel="Guesses", ylabel="Games", ylim=(0, max(1, max(values) * 1.15)))
    axes.set_axisbelow(True)
    axes.grid(axis='y', color='#e4e7eb')
    axes.spines[['top', 'right']].set_visible(False)
    plt.show()

    return failed_words, root


def show_live_board(history, color, show_header=False):
    if color:
        print("\033[2J\033[H", end="")
    if color or show_header:
        print("Wordle Solver · Live game")
        print("Feedback: 0 gray (.)  ·  1 yellow (Y)  ·  2 green (G)")

    if history:
        print()
    for turn, (guess, pattern) in enumerate(history, start=1):
        if color:
            tiles = [f"\033[{TILE_COLORS[value]}m{{}}\033[0m" for value in pattern]
            blank_row = ' '.join(tile.format('     ') for tile in tiles)
            letter_row = ' '.join(tile.format(f'  {letter}  ') for tile, letter in zip(tiles, guess))
            indent = ' ' * (len(str(turn)) + 2)
            print(f"{indent}{blank_row}")
            print(f"{turn}  {letter_row}")
            print(f"{indent}{blank_row}")
            print()
        else:
            tiles = [f"{letter}[{'.YG'[value]}]" for letter, value in zip(guess, pattern)]
            print(f"{turn}  {' '.join(tiles)}")


def terminal_supports_color():
    if (not sys.stdin.isatty() or not sys.stdout.isatty()
            or os.environ.get('TERM') == 'dumb' or 'NO_COLOR' in os.environ):
        return False
    if os.name != 'nt':
        return True

    import ctypes
    import msvcrt
    from ctypes import wintypes

    console = ctypes.windll.kernel32
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdout.fileno()))
    mode = wintypes.DWORD()
    if not console.GetConsoleMode(handle, ctypes.byref(mode)):
        return False

    enable_processed_output = 0x0001
    enable_virtual_terminal_processing = 0x0004
    flags = enable_processed_output | enable_virtual_terminal_processing
    return bool(console.SetConsoleMode(handle, wintypes.DWORD(mode.value | flags)))


def show_menu_logo():
    color = terminal_supports_color()
    green = f"\033[{TILE_COLORS[2]}m" if color else ''
    reset = "\033[0m" if color else ''
    tile_border = '+' + '---+' * 6
    border = f'{tile_border}   {tile_border}'
    title = '   '.join(
        '|' + ''.join(f'{green} {letter} {reset}|' for letter in word)
        for word in ('WORDLE', 'SOLVER')
    )
    print(f"\n{border}\n{title}\n{border}\n")


def test_with_unknown_words(root_node):
    """Interactive mode to help a human player with a live Wordle game."""
    color = terminal_supports_color()
    history = []
    curr = root_node
    for turn in range(1, 7):
        show_live_board(history, color, show_header=(turn == 1))
        guess = curr.guess.upper()
        print(f"\nTurn {turn} of 6  ·  {guess}")

        while True:
            try:
                feedback = input("Feedback > ").strip()
            except EOFError:
                print("\nLive game ended.")
                return None
            if len(feedback) == 5 and all(tile in '012' for tile in feedback):
                break
            print("Enter five digits using 0, 1, or 2 (for example, 20100).")

        pattern = tuple(int(tile) for tile in feedback)
        history.append((guess, pattern))
        if feedback == '22222':
            show_live_board(history, color)
            unit = "guess" if turn == 1 else "guesses"
            print(f"\nSolved {guess} in {turn} {unit}.")
            return curr.guess
        if turn == 6 or pattern not in curr.children:
            show_live_board(history, color)
            if turn == 6:
                print("\nUnsolved after 6 guesses.")
            else:
                print("\nThe strategy tree has no next guess for that feedback.")
            return None

        curr = curr.children[pattern]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Play Wordle or benchmark the solver.")
    parser.add_argument("--verbose", action="store_true", help="show every guess in benchmark runs")
    args = parser.parse_args()

    try:
        sync_answers(ANSWERS_FILE, date.today())
    except (OSError, ValueError) as error:
        print(f"Could not sync answer history. Using the saved file. {error}", file=sys.stderr)
    answer_words = load_answer_words()

    # Entry point: Load the tree or build it, then provide a menu.
    root = load_tree()

    if root is None:
        _, root = test_module("salet", all_words_start, answer_words, verbose=args.verbose)
        save_tree(root)

    while True:
        show_menu_logo()
        print("1. Play Live Game")
        print("2. Run Full Test/Benchmark")
        print("3. Exit")

        try:
            choice = input("Select an option: ").strip()
            if choice == '1':
                test_with_unknown_words(root)
            elif choice == '2':
                test_module("salet", all_words_start, answer_words, verbose=args.verbose)
                input("\nPress Enter to return to the main menu.")
            elif choice == '3':
                break
            else:
                print("Enter 1, 2, or 3.")
        except EOFError:
            break
else:
    answer_words = load_answer_words()
