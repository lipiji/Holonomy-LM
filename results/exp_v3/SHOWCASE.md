# Holonomy-LM Diverse Real-Case I/O Showcase Report

## 0. Overall Multi-Task Scorecard

| Model Run | Arch | Params | `d_ff` | Mean Ref PPL (12 cases, ↓) | Keyword Accuracy (All) | Long-Ctx (>2K OOD) Hits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `sft_small_deltanet_hybrid` | `deltanet_hybrid` | 57,282,552 | 1856 | **60.88** | 4/25 (16.0%) | 0/4 |
| `sft_small_holonomy_full` | `holonomy_full` | 57,506,560 | 1792 | **51.80** | 4/25 (16.0%) | 0/4 |
| `sft_small_holonomy_pure` | `holonomy_pure` | 57,928,532 | 1792 | **103.77** | 5/25 (20.0%) | 0/4 |
| `sft_small_llama_rope` | `llama_rope` | 57,745,920 | 1920 | **81.41** | 3/25 (12.0%) | 0/4 |
| `sft_small_mamba_hybrid` | `mamba_hybrid` | 57,245,616 | 1856 | **56.91** | 1/25 (4.0%) | 0/4 |

---

## 1. Code Generation & Debugging

### Case `code_palindrome` — Python Function: Palindrome Checker

- **Instruction**: Write a Python function `is_palindrome(text)` that checks whether a string reads the same forwards and backwards, ignoring spaces and capitalization. Include a short example.
- **Expected Keywords**: `['def is_palindrome', 'return']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 41 | **4.41** | 1/2 | — | def check_string(s): ⏎     if s == s[::-1]: ⏎         return True ⏎     else: ⏎         return False |
| `holonomy_full` | 41 | **4.56** | 2/2 | 1.94 | def is_palindrome(text): ⏎     # Create an empty list to store the reversed strings ⏎     reversed = text[::-1] ⏎  ⏎     # Check if the reversed string contains any longer characters ⏎     if text == reversed: ⏎         return True ⏎     else: ⏎         return False |
| `holonomy_pure` | 41 | **5.91** | 2/2 | 1.59 | def is_palindrome(s): ⏎     # Create an empty list to store the characters ⏎     s = ''.join([i for i in range(0, len(s) + 1))] ⏎     return s ⏎  ⏎ # Driver code ⏎ s = "the" ⏎ print(is_palindrome(s)) |
| `llama_rope` | 41 | **4.85** | 2/2 | — | def is_palindrome(text): ⏎     return text == text[::-1] |
| `mamba_hybrid` | 41 | **5.51** | 1/2 | — | def check_palindrome(text): ⏎     # Create an empty dictionary to store the characters of each character ⏎     char_count = {} ⏎  ⏎     # Iterate through each character in the string ⏎     for char in text: ⏎         if char.isalpha(): ⏎             char_count[char] += 1 ⏎         else: ⏎             char_count[char] = 1 ⏎  ⏎     # Return the list of charact... |

### Case `code_bugfix` — Python Debugging: Off-by-One Loop

- **Instruction**: Find and fix the bug in the following Python function, and explain why it fails.
- **Input**:
```text
def sum_list(nums):
    total = 0
    for i in range(1, len(nums)):
        total += nums[i]
    return total
```
- **Expected Keywords**: `['0', 'range(len']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 79 | **57.59** | 1/2 | — | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total / len(nums) |
| `holonomy_full` | 79 | **42.17** | 1/2 | 1.90 | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total |
| `holonomy_pure` | 79 | **45.10** | 1/2 | 1.79 | def find_sum_of_list(nums): ⏎     result = 0 ⏎     for num in nums: ⏎         result += nums[0] + nums[1] ⏎     return result |
| `llama_rope` | 79 | **45.73** | 1/2 | — | def sum_list(nums): ⏎     """ ⏎     Calculates the sum of all the numbers in the given list. ⏎  ⏎     Parameters: ⏎     nums (int i = 0, len(nums) - 1) ⏎      ⏎     Returns: ⏎         total: The sum of all the numbers in the given list. ⏎     """ ⏎     return total |
| `mamba_hybrid` | 79 | **36.24** | 0/2 | — | def sum_list(nums): ⏎     """ ⏎     Calculates the sum of all numbers in a list. ⏎      ⏎     Args: ⏎         nums (list): The list to be sorted. ⏎         total += nums[nums]) ⏎  ⏎     return total |

### Case `code_trace` — Python Variable State Execution Trace

- **Instruction**: Trace the following Python code step by step and give the exact final printed values of x and y.
- **Input**:
```text
x = 5
y = 12
x, y = y, x + y
x = x * 2
print(x, y)
```
- **Expected Keywords**: `['24', '17']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 60 | **31.97** | 0/2 | — | def print_for_new_values(x): ⏎     for i in range(1, x+1): ⏎         print(i) ⏎  ⏎ print_for_new_values(5) # Output: [0, 1, 2, 3, 4, 5] |
| `holonomy_full` | 60 | **25.65** | 0/2 | 1.83 | x = 6 ⏎ y = 10 ⏎  ⏎ print(x, y) |
| `holonomy_pure` | 60 | **37.11** | 0/2 | 1.63 | The sum of x and y is: 10. |
| `llama_rope` | 60 | **31.61** | 0/2 | — | x = 5 ⏎ x = 15 ⏎ y = 10 ⏎  ⏎ # Output ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 ⏎ # x = 15 |
| `mamba_hybrid` | 60 | **27.36** | 0/2 | — | x = 5 ⏎ y = 10 ⏎ print(x, y) |

---

## 2. Multi-Step Math & Logic

### Case `math_bakery` — Multi-Step Arithmetic Word Problem

- **Instruction**: Solve step by step:
A bakery makes 24 croissants per hour. It bakes for 3 hours, sells 50 croissants, and packs the remaining croissants into boxes of 2. How many boxes are filled?
- **Expected Keywords**: `['11']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 52 | **46.82** | 0/1 | — | The total number of croissants is 24 x 4 = <<24*4=72>>72 ⏎ There are 48 - 72 = <<48-72=12>>12 boxes left to be filled. ⏎ #### 12 |
| `holonomy_full` | 52 | **45.19** | 0/1 | 1.86 | The total number of croissants is 24/2 = <<24/2=12>>12. ⏎ So in total, it bakes 12+5 = <<12+5=15>>15 hours. ⏎ #### 15 |
| `holonomy_pure` | 52 | **54.84** | 0/1 | 1.73 | The store stores 1/2*30 = <<1/2*30=5>>5 bags of lollipops. ⏎ So in total, there are 15+4 = <<15+4=16>>16 boxes of lollipops. ⏎ #### 16 |
| `llama_rope` | 52 | **38.86** | 0/1 | — | The total number of mariees is 24/2 = <<24/2=12>>12 mariees ⏎ There are 24-3 = <<24-3=18>>18 mariees ⏎ #### 18 |
| `mamba_hybrid` | 52 | **50.41** | 0/1 | — | The total number of croissants is 4*60 = <<4*60=120>>120 ⏎ The total number of croissants in the table is 120+120 = <<120+120=240>>240 ⏎ #### 240 |

### Case `logic_order` — Transitive Relational Deduction

- **Instruction**: Alice is taller than Bob. Bob is taller than Carol. David is taller than Alice. Who is the shortest and who is the tallest? Show the full ranking from shortest to tallest.
- **Expected Keywords**: `['Carol', 'David']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 41 | **395.67** | 0/2 | — | John is smaller than Jack, so he is more than just a single person. He is also known for his strong, boldness and determination to reach the top of the world. The distance between the two is the longest, which is approximately 3 miles (3 miles) long. ⏎  ⏎ John is taller than Bob because 2 x 1/2 = 4. ⏎ He is more than just a single person because 5 - 1 = <<5-... |
| `holonomy_full` | 41 | **270.35** | 0/2 | 2.09 | The smallest of John's tallest, Jack is taller than Bob. |
| `holonomy_pure` | 41 | **942.38** | 0/2 | 1.94 | John is a perfect square, with a height of 2 feet. He is tall and weighs 1/2 as many feet as he is in his right hand. The average length of his triangle is 4 inches long because 3 x 2 = <<3*2=6>>6 ⏎ The longest distance from the first point is 6 feet because 8 - 5 = <<8-5=4>>4 ⏎ The longest distance between him and his friend is 4 feet tall because 4 + 4 + 7... |
| `llama_rope` | 41 | **367.38** | 0/2 | — | The longest of John's three is a tall, dark brown, and beautiful brown. The longest is the longest and most famous, with a height of 6 inches. The longest is the longest, with a height of 6 inches. The longest is the longest, with a height of 6 inches. ⏎  ⏎ The longest is the longest, with a height of 6 inches. The length of the longest is 4 inches. The long... |
| `mamba_hybrid` | 41 | **338.76** | 0/2 | — | The closest of Bob is the smallest of Bob. I'm a little older than Jack, so I can see how much you have been in the distance. ⏎  ⏎ First, let's say you're the shortest of Bob: ⏎ 1. Jack is the longest of Bob: 2. Jack is the longest of Bob: 3. Jack is the longest of Bob: 4. Jack is the smallest of Bob: 5. Jack is the longest of Bob: 8. Jack is the longest of ... |

### Case `logic_syllogism` — Deductive Syllogism

- **Instruction**: All servers in Cluster B run Linux. Every Linux machine in the lab uses SSH keys for login. Server-9 is in Cluster B. Does Server-9 use SSH keys? Explain concisely.
- **Expected Keywords**: `['Yes', 'Linux']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 44 | **19.95** | 0/2 | — | To optimize your database, you can use a combination of SQL and SQL to manage your database. Here are some steps that could be taken: ⏎  ⏎ 1. **SQL:** The first step in the database is to store the data in a database. This will help you save the data in a secure manner. ⏎  ⏎ 2. **SQL:** The first step in the database is to store the data in a database. This ... |
| `holonomy_full` | 44 | **21.13** | 0/2 | 2.06 | The server-9 server-9 uses Siri's password and has a username, password, and password that can be used to connect to your computer. The server-9 uses Microsoft's password and has a password for the user. |
| `holonomy_pure` | 44 | **105.02** | 0/2 | 1.70 | One example of a server-side language that can be used to access the network from scratch is the Microsoft Windows operating system. This is a popular operating system for running and maintaining the operating system. It has a large number of operating systems, including Windows 8, Windows 10, and Windows 11. The operating system uses it as an interface for ... |
| `llama_rope` | 44 | **24.01** | 0/2 | — | Here are some steps to follow when you need a password: ⏎  ⏎ 1. **Data and Data:** The first step in creating a password is to create a database that stores the data, which is then stored on the server's website. This can be done by using the `data` library of your computer or web browser. ⏎  ⏎ 2. **Data and Data:** The second step in creating a password is ... |
| `mamba_hybrid` | 44 | **22.23** | 0/2 | — | Here are some common types of server-based systems that can be used to store and manage files: ⏎  ⏎ 1. Networking: This is a type of server-based system that allows users to access the files from anywhere with a single file or network. It is used by the server-based system for data analysis, data analysis, and other applications. ⏎  ⏎ 2. Networking: This is ... |

---

## 3. Long-Context (>2K OOD) State Tracking

### Case `long_code_state` — 2.4K-Token Python Module Dynamic Variable Tracking

- **Instruction**: Read the entire Python module carefully. Tracking all swaps and reassignments, what are the final values of PRIMARY_PORT and BACKUP_PORT?
- **Input**:
```text
# Production Telemetry & Routing Service Module
import math
import time
from typing import Dict, List, Optional

PRIMARY_PORT = 8000
BACKUP_PORT = 9000
RETRY_LIMIT = 3

def compute_moving_average_1(values: List[float], window: int = 3) -> List[float]:
    """Compute sliding movin
... [total 8585 chars]
```
- **Expected Keywords**: `['8443', '9443']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 3535 | **105.90** | 0/2 | — | def compute_moving_average_22(values): ⏎     """Compute the current state of a given list of operations""" ⏎     # Initialize the current state of the list ⏎     current_state = 0 ⏎     current_state = 0 ⏎  ⏎     # Iterate through each element in the current state ⏎     for val in data: ⏎         if val > current_state: ⏎             current_state = current_... |
| `holonomy_full` | 3535 | **89.64** | 0/2 | 1.71 | def compute_save_average_22(values): ⏎     """Calculate the sum of all the values in a list""" ⏎     for value in values: ⏎         min = value * value ⏎     return (min, min) ⏎  ⏎ if __name__ == '__main__': ⏎     data = [1, 2, 3, 4, 5] ⏎     print(compute_save_average_22(values)) |
| `holonomy_pure` | 3535 | **364.82** | 0/2 | 1.79 | def get_median(data): ⏎     """ ⏎     This function takes in a data structure and returns the index of the item from the given list ⏎     """ ⏎  ⏎     if len(data) < 0: ⏎         return None ⏎  ⏎     left = [] ⏎     right = [x for x in data[1:] if x > 0] ⏎     right = [x for x in data if x == pivot] ⏎     return [x for x in data if x < pivot] |
| `llama_rope` | 3535 | **2393.04** | 0/2 | — | def get_size = 0.get_list = float(len(minutes=0.pop()[0.pop_value[0.index.val = min_1.set_countsorted_len_1.pop = set_2 = sorted(map = [int: int in the index = 0.append((xlen(get_list) |
| `mamba_hybrid` | 3535 | **224.36** | 0/2 | — | def compute_rates_of_prices(values, values): ⏎     """Calculate the mean of all elements in a list""" ⏎     for i in range(len(values)): ⏎         for j in range(len(values[i])): ⏎             if values[j] > values[j]: ⏎                 return True ⏎             else: ⏎                 return False |

### Case `long_prose_update` — 2.5K-Token Engineering Log Dynamic Fact Tracking

- **Instruction**: Based on the full chronological log above, who is the CURRENT Lead Engineer of Project Atlas and what is its CURRENT primary deployment region?
- **Input**:
```text
PROJECT ATLAS — CHRONOLOGICAL ENGINEERING LOG
Week 1: Project Atlas launched with Dr. Maya Patel appointed as Lead Engineer. Initial production cluster was provisioned in region us-east with 32 compute nodes.

Week 2: Conducted security audit of internal RPC certificates and rota
... [total 9274 chars]
```
- **Expected Keywords**: `['Kenji Sato', 'eu-central']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 1726 | **218.91** | 0/2 | — | Week 45: Test for implementation of a new system for implementing the network's performance testing to reduce memory copies during training. ⏎  ⏎ Week 35: Test for implementation of a new system for delivery runbooks, including the use of virtual assistants or virtual assistants, and team members to improve efficiency and effectiveness in the process. |
| `holonomy_full` | 1726 | **188.48** | 0/2 | 1.92 | The number of tasks in the network that were previously completed is $40 to complete. |
| `holonomy_pure` | 1726 | **484.97** | 0/2 | 1.77 | 21-35: The first step in implementing this strategy is to ensure that all the remaining parts of the network are updated with new data. ⏎  ⏎ 22-36: In summary, the final phase of the delivery process is a total of 2*10 = <<2*10=20>>20 steps. ⏎  ⏎ In summary, the second stage of the development of a single-use dataset for the first time is the first step in i... |
| `llama_rope` | 1726 | **801.79** | 0/2 | — | #### 24 ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎ This is a process to date with the development of the system. The first step-up ⏎  ⏎ # -cope testing and the finalization. ⏎  ⏎ # version 2/O usage. ⏎  ⏎ import time ⏎  ⏎  ⏎  ⏎ from datetime. |
| `mamba_hybrid` | 1726 | **295.56** | 0/2 | — | In summary, the final security audit of internal Unicorn Center, including its main source code, is updated to cover all available data. |

---

## 4. Instruction Following & Formatting

### Case `inst_bullets` — 3-Bullet Technical Summary

- **Instruction**: Summarize the following paragraph into exactly 3 short bullet points.
- **Input**:
```text
Modern electric grids must balance power supply and demand every second. Solar and wind generation reduce carbon emissions dramatically, yet their output varies with weather. Grid-scale lithium batteries and pumped hydro storage absorb excess daytime energy and release it during evening peaks.
```
- **Expected Keywords**: `['-', 'grid']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 70 | **53.66** | 2/2 | — | The statement "very hot and wind generation need to balance the grid-scale battery life of a grid-scale battery life of a grid-scale battery life of a grid-scale battery life of a grid-scale battery life of a grid-scale battery life of a grid-scale battery life of a grid-scale battery life of a grid-scale battery life of a grid-scale battery life of a grid-s... |
| `holonomy_full` | 70 | **46.34** | 1/2 | 2.10 | The main difference between the two is the use of solar and wind power. The main difference between these two is the use of solar and wind power. ⏎  ⏎ In summary, the main difference between the two is the use of solar and wind power. This means that the use of solar and wind power can reduce the amount of energy needed to meet the needs of the individual el... |
| `holonomy_pure` | 70 | **81.98** | 1/2 | 1.69 | The two types of electric vehicles are: ⏎ 1. Energy-efficient appliances such as solar or wind power can be used to generate electricity. This means that the battery is stored in a single-use space, which can be converted into electricity by the sun. ⏎ 2. Energy-efficient appliances and appliances can also be used to reduce energy consumption. ⏎ 3. Energy-ef... |
| `llama_rope` | 70 | **61.09** | 0/2 | — | The given paragraph is the first step in reducing greenhouse gas emissions. The final sentence is: "The future of electric cars will be at a higher cost than the current demand for electricity." This paragraph is an example of how wind power can be used to reduce greenhouse gas emissions. |
| `mamba_hybrid` | 70 | **48.26** | 0/2 | — | The main difference between the two sides is that the current system needs to be fully charged for the first time in a week or so. This means that the current system needs to be able to meet the demand for electricity, which can lead to increased energy consumption and increase energy efficiency. |

### Case `inst_json` — Structured JSON Extraction

- **Instruction**: Extract the person's name, role, and city from the text and output ONLY a valid JSON object with keys `name`, `role`, and `city`.
- **Input**:
```text
Elena Rostova works as a Robotics Engineer based in Zurich.
```
- **Expected Keywords**: `['Elena Rostova', 'Robotics Engineer', 'Zurich', '{']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 55 | **36.03** | 0/4 | — | The person's name is "John" or "John". |
| `holonomy_full` | 55 | **26.81** | 0/4 | 1.93 | The person's name is 'Karen' or 'Karen' or 'Karen' is used to store the data, such as the name of the company or the company. |
| `holonomy_pure` | 55 | **43.64** | 0/4 | 1.59 | The given URL is an HTTP request. The URL of the given HTML document is: "https://www.example.com/search"> ⏎  ⏎ This code uses a BeautifulSoup object to store data from the database, which can be used to create a database for the given data. |
| `llama_rope` | 55 | **29.38** | 0/4 | — | The person is responsible for creating an AI assistant. |
| `mamba_hybrid` | 55 | **17.56** | 0/4 | — | The person's name is "Elena" and the name of the user is "Elena". |

---

## 5. Technical & Scientific Q&A

### Case `qa_ds` — Algorithms: Hash Table vs Binary Search Tree

- **Instruction**: Compare a hash table and a balanced binary search tree in terms of average lookup time complexity and key ordering.
- **Expected Keywords**: `['O(1)', 'O(log']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 25 | **62.96** | 0/2 | — | A hash table is an efficient way to store multiple values, while a single string can be used to store multiple values or values. Here are some common ways that a hash table can be used: ⏎  ⏎ 1. A hash table is a simple, easy-to-use language that can be used to store multiple values and values. This can be done by using a hash table or a hash table, where the... |
| `holonomy_full` | 25 | **61.32** | 0/2 | 2.11 | A linear search tree is a complex, multi-dimensional array that can be used to create a linear search tree. It's a simple and efficient way to generate a linear search tree by using the following steps: ⏎  ⏎ 1. **Create a binary search tree:** The first step in creating a binary search tree is to use the `string` function to find the maximum value of the giv... |
| `holonomy_pure` | 25 | **99.36** | 0/2 | 1.70 | The given binary tree is an array of integers that can be used to store the input data. The hash function takes in two variables, `1` and `2`. It then returns a list of values for each value of the value of the value of the value of the value of the value of the value of the value of the value of the value of the value of the value of the value of the value ... |
| `llama_rope` | 25 | **47.12** | 0/2 | — | A secure binary search tree is a type of binary search tree that can be used to store the data, such as a list or a list of numbers. It is typically used for storing and maintaining a database with the given values. The tree is also known for its high-level programming language, which means it can use multiple languages to store and retrieve data. |
| `mamba_hybrid` | 25 | **44.03** | 0/2 | — | A hash table is an array that contains the values for each value in the hash table, while a hash table is a list of all values in the hash table. A hash table is a list of all values in the hash table, with each element being the sum of its elements in the hash table and the value of the hash table. The hash table is an array containing the values for each v... |

### Case `qa_network` — Systems: TCP Three-Way Handshake

- **Instruction**: Explain the three steps of the TCP three-way handshake clearly and concisely.
- **Expected Keywords**: `['SYN', 'ACK']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 21 | **306.21** | 0/2 | — | The two sides of the route are: ⏎ 1. The first step is to determine which one is the most important part of the route, and what it means for each other. This includes the following steps: ⏎  ⏎ 2. The first step is to determine which one is the most important part of the route. This involves finding the right way or any other option that may be necessary to c... |
| `holonomy_full` | 21 | **227.61** | 0/2 | 1.95 | The two-way message is a key step in the network's communication process, where the two-way message is shared between the two parties, and the message is shared between them. The two-way message is often used to convey the message that it is not shared between the two parties, but instead of being connected with one another or both. |
| `holonomy_pure` | 21 | **461.74** | 1/2 | 1.69 | The two main components of the attack are: ⏎ 1. The first step in maintaining a secure and secure network is to ensure that all the nodes in the network have access to the network, including the network's data, and the network's security system. This includes the following steps: ⏎  ⏎ 2. The next step is to ensure that the network is open-source and accessib... |
| `llama_rope` | 21 | **217.28** | 0/2 | — | 1. **The first step in the privacy and security of the network is to provide a clear and accurate response to the network's data, which can be used to identify and prevent unauthorized access or unauthorized access. ⏎ 2. **The second step in the privacy and security of the network is to ensure that it is secure and secure, as well as to protect against cyber... |
| `mamba_hybrid` | 21 | **224.73** | 0/2 | — | The two steps of theIP are: ⏎ 1. **Categorization:** The first step is to determine which one is most important, and what one is most important. This involves finding a way to express the message or make it clear that there is no need for a particular message or message. ⏎ 2. **Predictive:** The second step is to find the difference between the two steps. Fo... |

---

## 6. Unsupervised Contradiction / Paradox Curvature Radar (Holonomy Exclusive)

### `paradox_timeline` — Temporal Contradiction Radar (Natural Language)

| Model | Clean $\kappa$ | Paradox $\kappa$ | Curvature $\Delta\%$ | Think (Clean → Paradox) | Paradox Judgment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | — | — | — | — | The passage contains a logical parallel that is: "The trip was just a small fee" and it appears as if the ticket was not in use for the first time. |
| `holonomy_full` | 0.05916 | 0.05660 | **-4.3%** | 2.03 → 2.15 | The passage is an interesting statement about the passage, which states that there are no significant differences between the two events and how they have changed their course of action. The conclusion is that the passage does not contain a |
| `holonomy_pure` | 0.04308 | 0.03726 | **-13.5%** | 1.92 → 2.03 | The sentence "I'm sorry, I don't think you could have taken an additional step in this direction." |
| `llama_rope` | — | — | — | — | The passage contains a logical explanation for why she had been working on the trip and was unable to reach her destination. |
| `mamba_hybrid` | — | — | — | — | The passage is a logical conclusion. |

### `paradox_code` — Structural Coherence Radar (Python Code)

| Model | Clean $\kappa$ | Paradox $\kappa$ | Curvature $\Delta\%$ | Think (Clean → Paradox) | Paradox Judgment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | — | — | — | — | def compute_factorial(n): ⏎     if n <= 0: ⏎         return 0 ⏎     elif n % 2 != 0: ⏎         result = 1 ⏎     else: ⏎         result = 1 ⏎         for i in range( |
| `holonomy_full` | 0.03849 | 0.02914 | **-24.3%** | 1.71 → 1.72 | def test_factorial(n): ⏎     result = 0 ⏎     for i in range(1, n + 1): ⏎         result += (n * (i - n * (i - n)) ⏎     return result |
| `holonomy_pure` | 0.03378 | 0.03154 | **-6.7%** | 1.74 → 1.75 | def factorial(n): ⏎     if n == 0: ⏎         return 1 ⏎     else: ⏎         result = 1 ⏎     for i in range(2, n+1): ⏎         result *= i ⏎     return result |
| `llama_rope` | — | — | — | — | The code snippet is a valid Python code snippet that takes an input and returns the sum of all possible values in the given list. The function returns a list of integers which contains only true numbers. |
| `mamba_hybrid` | — | — | — | — | def compute_factorial(n): ⏎     if n == 0: ⏎         return 0 ⏎     else: ⏎         result = 0 ⏎         for i in range(2, n + 1): ⏎             result *= i |

---

## 7. Zero-CoT Test-Time Latent Compute Scaling (K = 1 vs 3 vs 6)

| Model | Case | K=1 Ref PPL (steps) | K=3 Ref PPL (steps) | K=6 Ref PPL (steps) | K=6 Output Preview |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `holonomy_full` | `code_trace` | 25.16 (1.00) | 25.65 (1.83) | **26.57** (2.56) | x = 6 ⏎ y = 10 ⏎  ⏎ print(x, y) |
| `holonomy_full` | `math_bakery` | 47.58 (1.00) | 45.19 (1.86) | **43.16** (2.83) | The total number of croissants is 24/2=<<24/2=12>>12. ⏎ So in total, it bakes 12*3=<<12*3=36>>36 tables. ⏎ #### 36 |
| `holonomy_full` | `logic_order` | 265.07 (1.00) | 270.35 (2.09) | **277.49** (3.34) | The smallest of John's tallest, Jack is taller than Bob. |
| `holonomy_pure` | `code_trace` | 37.89 (1.00) | 37.11 (1.63) | **36.50** (2.20) | The sum of x and y is 10. |
| `holonomy_pure` | `math_bakery` | 55.22 (1.00) | 54.84 (1.73) | **54.93** (2.47) | The store stores 1/2*30 = <<1/2*30=5>>5 bags of lollipops. ⏎ So in total, there are 15+4 = <<15+4=16>>16 boxes of lollipops. ⏎ #### 16 |
| `holonomy_pure` | `logic_order` | 935.47 (1.00) | 942.38 (1.94) | **969.67** (2.97) | John is a perfect square, with a height of 2 feet. He is tall and weighs 1/2 as many feet as he is in his right hand. The average length of his triangle is 4 inches because 3 times 2 is equal to the total number of feet  |
