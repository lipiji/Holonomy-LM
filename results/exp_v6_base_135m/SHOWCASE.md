# Holonomy-LM Diverse Real-Case I/O Showcase Report

## 0. Overall Multi-Task Scorecard

| Model Run | Arch | Params | `d_ff` | Mean Ref PPL (12 cases, ↓) | Keyword Accuracy (All) | Long-Ctx (>2K OOD) Hits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `sft_base_deltanet_hybrid` | `deltanet_hybrid` | 134,571,360 | 2496 | **29.05** | 4/25 (16.0%) | 0/4 |
| `sft_base_holonomy_full` | `holonomy_full` | 135,754,989 | 2432 | **29.47** | 4/25 (16.0%) | 0/4 |
| `sft_base_holonomy_v6` | `holonomy_v6` | 136,460,017 | 2496 | **30.04** | 3/25 (12.0%) | 0/4 |
| `sft_base_llama_rope` | `llama_rope` | 135,973,632 | 2496 | **48.91** | 5/25 (20.0%) | 0/4 |
| `sft_medium_deltanet_hybrid` | `deltanet_hybrid` | 343,062,280 | 3328 | **22.40** | 5/25 (20.0%) | 0/4 |
| `sft_medium_holonomy_full` | `holonomy_full` | 343,167,853 | 3200 | **25.46** | 4/25 (16.0%) | 0/4 |
| `sft_medium_llama_rope` | `llama_rope` | 343,843,840 | 3392 | **38.64** | 3/25 (12.0%) | 0/4 |

---

## 1. Code Generation & Debugging

### Case `code_palindrome` — Python Function: Palindrome Checker

- **Instruction**: Write a Python function `is_palindrome(text)` that checks whether a string reads the same forwards and backwards, ignoring spaces and capitalization. Include a short example.
- **Expected Keywords**: `['def is_palindrome', 'return']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 41 | **3.15** | 2/2 | — | def is_palindrome(text): ⏎     return text == text[::-1] |
| `holonomy_full` | 41 | **3.20** | 2/2 | 1.44 | def is_palindrome(text): ⏎     return text == text[::-1] |
| `holonomy_v6` | 41 | **3.17** | 2/2 | 1.55 | def is_palindrome(text): ⏎     return text == text[::-1] |
| `llama_rope` | 41 | **2.97** | 2/2 | — | def is_palindrome(text): ⏎     return text == text[::-1] |
| `deltanet_hybrid` | 41 | **2.94** | 2/2 | — | def is_palindrome(text): ⏎   return text == text[::-1] |
| `holonomy_full` | 41 | **3.41** | 1/2 | 1.68 | def isPalindrome(text): ⏎     return text == text[::-1] |
| `llama_rope` | 41 | **2.70** | 2/2 | — | def is_palindrome(text): ⏎   return text == text[::-1] |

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
| `deltanet_hybrid` | 79 | **40.62** | 1/2 | — | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total |
| `holonomy_full` | 79 | **29.16** | 1/2 | 1.60 | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total |
| `holonomy_v6` | 79 | **36.70** | 0/2 | 1.55 | The function returns the sum of all the numbers from 1 to n. The function returns the sum of all the numbers from 1 to n. If the number is greater than or equal to a given number, then it is not possible for the function to be repeated. Therefore, the function returns the sum of all the numbers from 1 to n. |
| `llama_rope` | 79 | **27.97** | 1/2 | — | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total |
| `deltanet_hybrid` | 79 | **37.51** | 1/2 | — | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total |
| `holonomy_full` | 79 | **39.62** | 1/2 | 1.80 | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total |
| `llama_rope` | 79 | **34.92** | 0/2 | — | def sum_list(nums): ⏎     return sum([sum(x - 1) for x in nums]) |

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
| `deltanet_hybrid` | 60 | **28.83** | 0/2 | — | The given code uses a for loop to iterate over the range of 0-10 and prints the result. The print() function takes in an integer array as input and returns the value of y. If the input is not 0, then the print() function will return the value of y. |
| `holonomy_full` | 60 | **12.35** | 0/2 | 1.50 | The final printed value of x is 5. |
| `holonomy_v6` | 60 | **21.98** | 0/2 | 1.55 | x = 5 ⏎ y = 12 ⏎ x = 12 ⏎ y = 12 ⏎  ⏎ # Print the values of x and y ⏎ print(x, y) |
| `llama_rope` | 60 | **20.50** | 0/2 | — | x = 5 ⏎ y = 12 ⏎ x = 12 ⏎ x = y * 2 ⏎ print(x, y) |
| `deltanet_hybrid` | 60 | **16.57** | 0/2 | — | The final print value of x and y is 10. |
| `holonomy_full` | 60 | **31.15** | 0/2 | 1.76 | #!/usr/bin/env python ⏎  ⏎ """ Trace the given code step by step. ⏎  ⏎     The final printed values of x and y are: ⏎     x - y = 12 ⏎     y - z = 12 ⏎     x + y = 12 ⏎  ⏎ """ ⏎ # This code is based on the Python 2.0 release. ⏎ # ⏎ # This code is based on the Python 2.0 release. ⏎ # ⏎ # The final printed values of x and y are: ⏎     x - y = 12 ⏎     y - z = ... |
| `llama_rope` | 60 | **28.21** | 0/2 | — | x = 5 ⏎ y = 12 ⏎  ⏎ # Output: ⏎ # The final printed value of x is 12 ⏎ # The final printed value of y is 12 |

---

## 2. Multi-Step Math & Logic

### Case `math_bakery` — Multi-Step Arithmetic Word Problem

- **Instruction**: Solve step by step:
A bakery makes 24 croissants per hour. It bakes for 3 hours, sells 50 croissants, and packs the remaining croissants into boxes of 2. How many boxes are filled?
- **Expected Keywords**: `['11']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 52 | **36.29** | 0/1 | — | The total number of croissants is 24/3=<<24/3=8>>8. ⏎ So, there are 8*2=<<8*2=16>>16 croissants in the bakery. ⏎ #### 16 |
| `holonomy_full` | 52 | **39.58** | 0/1 | 1.36 | The bakery uses 24/3=<<24/3=8>>8 croissants per hour. ⏎ So, it has 24*4=<<24*4=96>>96 croissants in total. ⏎ #### 96 |
| `holonomy_v6` | 52 | **33.73** | 0/1 | 1.55 | The bakery makes 24/3=<<24/3=8>>8 croissants per hour. ⏎ So it bakes 8*2=<<8*2=16>>16 croissants in total. ⏎ #### 16 |
| `llama_rope` | 52 | **38.81** | 0/1 | — | The bakery makes 24 x 3 = <<24*3=72>>72 croissants per hour. ⏎ So, 72 / 1.5 = <<72/1.5=36>>36 croissants are stored in boxes. ⏎ Therefore, 36 - 36 = <<36-36=6>>6 boxes are filled. ⏎ #### 6 |
| `deltanet_hybrid` | 52 | **27.08** | 0/1 | — | The bakery makes 24 x 3 = <<24*3=72>>72 croissants per hour. ⏎ So, it bakes 72/60 = <<72/60=2>>2 boxes of croissants per hour. ⏎ #### 2 |
| `holonomy_full` | 52 | **29.27** | 0/1 | 1.53 | The bakery makes 24/3=<<24/3=8>>8 boxes of croissants per hour. ⏎ It bakes 50/100*50=<<50/100*50=25>>25 boxes of croissants per hour. ⏎ So, the total number of boxes is 24+25+50+25 = <<24+25+50+25=150>>150 ⏎ #### 150 |
| `llama_rope` | 52 | **23.97** | 0/1 | — | The bakery makes 24 croissants/hour * 3 hours = <<24*3=72>>72 croissants ⏎ It bakes for 3 hours * 2 hours = <<3*2=6>>6 croissants ⏎ So the total number of croissants is 72 croissants + 6 croissants = <<72+6=84>>84 croissants ⏎ #### 84 |

### Case `logic_order` — Transitive Relational Deduction

- **Instruction**: Alice is taller than Bob. Bob is taller than Carol. David is taller than Alice. Who is the shortest and who is the tallest? Show the full ranking from shortest to tallest.
- **Expected Keywords**: `['Carol', 'David']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 41 | **138.18** | 0/2 | — | Bob is taller than Bob, so he is taller than Bob. He is taller than Bob, so he is taller than Bob. |
| `holonomy_full` | 41 | **235.66** | 0/2 | 1.34 | The longest and the smallest are the tallest, so they are the shortest. They are the tallest, so they are the tallest. The tallest is Bob's height, which is the highest point in the world. This is the tallest man on Earth, with a height of around 2 feet. The tallest man on Earth is the tallest man on Earth, with a height of around 2 feet. |
| `holonomy_v6` | 41 | **169.96** | 0/2 | 1.55 | Bob is taller than Bob, who is taller than Bob. |
| `llama_rope` | 41 | **210.28** | 1/2 | — | Bob, a tall, tall, and who is the tallest is a tall, tall, and tall person. He is taller than John. He is taller than John, which means that he is taller than John. David is taller than John, which means that he is taller than John. |
| `deltanet_hybrid` | 41 | **119.25** | 0/2 | — | Bob is tall, so he is taller than Bob. ⏎ Bob is shorter than Bob, so he is taller than Bob. ⏎ #### 5 |
| `holonomy_full` | 41 | **104.19** | 1/2 | 1.50 | The shortest and longest are: ⏎ 1. Bob ⏎ 2. Bob ⏎ 3. Bob ⏎ 4. Bob ⏎ 5. David ⏎ 6. David ⏎ 7. David ⏎ 8. David ⏎ 9. David ⏎ 10. David |
| `llama_rope` | 41 | **97.78** | 0/2 | — | Bob is taller than Bob, so he is taller than Bob. ⏎  ⏎ The full ranking from shortest to tallest is:  ⏎ - Bob is taller than Bob ⏎ - Bob is taller than Bob ⏎ - Bob is taller than Alice ⏎ - Bob is taller than Bob ⏎ - Bob is taller than Bob ⏎ - Bob is taller than Bob ⏎ - Bob is taller than Bob ⏎ - Bob is taller than Bob ⏎ - Bob is taller than Bob ⏎ - Bob is ta... |

### Case `logic_syllogism` — Deductive Syllogism

- **Instruction**: All servers in Cluster B run Linux. Every Linux machine in the lab uses SSH keys for login. Server-9 is in Cluster B. Does Server-9 use SSH keys? Explain concisely.
- **Expected Keywords**: `['Yes', 'Linux']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 44 | **7.39** | 0/2 | — | The server-9 server-9 server uses a connection to the server, which is the server's main server. The server-9 server-9 server uses a connection from the server to the server, which is the server's primary server. This server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-... |
| `holonomy_full` | 44 | **9.10** | 0/2 | 1.35 | The following is a simple and easy way to access the network of the cluster: ⏎  ⏎ 1. Open the project page: The first step is to open the project page. You can open it by clicking on the "Create" button in the top left corner of the project page. ⏎ 2. Open the project page: Once you have opened the project page, you will be able to access the network of the ... |
| `holonomy_v6` | 44 | **8.45** | 0/2 | 1.55 | If you are an operating system developer, you may have heard about the idea of using a command line to connect to a server or network. In this case, the command line is used to connect to a server or network and to access data from the server. The command line is used to send messages between the server and the user, which are sent to the server by the serve... |
| `llama_rope` | 44 | **8.99** | 0/2 | — | Each server in the lab has a specific role to play, and there are many different ways that you can use it. Some of the most common ways include: ⏎  ⏎ 1. **User-Agent**: This is the primary server that needs to be used by your server. It uses a combination of public and private keys to access the database, which is usually a local machine. ⏎  ⏎ 2. **User-Agen... |
| `deltanet_hybrid` | 44 | **7.92** | 0/2 | — | In cluster B, each server uses SSH keys to login. This means that in each cluster, there are two servers, one for each server and one for each server. The server-9 key is used to access the database and the server-9 key is used to access the database. In this case, the server-9 key is used to access the database and the server-9 key is used to access the dat... |
| `holonomy_full` | 44 | **7.54** | 0/2 | 1.58 | Server-9 and cluster A use a similar technique to that used by the server, but instead of using an SSH key, they use a different method called "fetching" which involves fetching the server's data from the server. This is done by running the command: ⏎  ⏎ ``` ⏎ https://localhost:8080/server-compose-server-compose-server-compose-server-compose-server-compose-s... |
| `llama_rope` | 44 | **9.61** | 0/2 | — | Server-9 and server-9 are both part of a cluster, so they each have their own unique username and password. However, there are some differences between the two. ⏎  ⏎ Server-9 uses a unique password for each machine, which is usually a combination of uppercase and lowercase letters, numbers, and special characters (such as `@` and `$`.). This makes it easy to... |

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
| `deltanet_hybrid` | 3535 | **91.32** | 0/2 | — | def compute_moving_average_22(values: List[float], window: int = 3): ⏎     """Compute the number of elements in a list""" ⏎     def compute_moving_average_22(self, values, window): ⏎         """Computes the number of elements in a list""" ⏎         return sum(values) / len(values) |
| `holonomy_full` | 3535 | **108.49** | 0/2 | 1.96 | def compute_moving_average_22(values: List[int], window: int) -> List[int] -> List[float] -> List[int] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] -> List[float] ->... |
| `holonomy_v6` | 3535 | **72.58** | 0/2 | 1.55 | import os ⏎ import json ⏎ import os.path ⏎ import json ⏎ import os.path.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.exceptions.ex... |
| `llama_rope` | 3535 | **1343.54** | 0/2 | — | # |
| `deltanet_hybrid` | 3535 | **71.01** | 0/2 | — | """ ⏎  ⏎ import requests ⏎ from collections import defaultdict ⏎  ⏎ # Create a new URL ⏎ url = "https://www.google.com/search?q=" + str(calculate_moving_average_22)) ⏎  ⏎ # Get the user input ⏎ user_input = input("Enter your input: ") ⏎  ⏎ # Get the user input ⏎ user_input = input("Enter your input (in this case, '-' or '-')): ⏎     if user_input == '+': ⏎  ... |
| `holonomy_full` | 3535 | **98.90** | 0/2 | 2.00 | class CacheShard: ⏎     def __init__(self): ⏎         self.cache = {} ⏎  ⏎     def add_item(self, item, value): ⏎         if isinstance(item, str): ⏎             raise ValueError("Item not added.") ⏎         else: ⏎             self.cache[item] = value ⏎  ⏎     def get_items(self): ⏎         return self.cache.get('items') |
| `llama_rope` | 3535 | **3335.82** | 0/2 | — | def getattr_ |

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
| `deltanet_hybrid` | 1726 | **84.00** | 0/2 | — | This is a comprehensive review of the current state of the industry in terms of the technology and the latest advancements in hardware and software development. The review will be updated to include new features and updates that will help us understand the latest trends in hardware, software, and software development. It will also provide an update on the la... |
| `holonomy_full` | 1726 | **82.03** | 0/2 | 1.82 | #!/usr/bin/env python ⏎  ⏎ import sys, time, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os, os |
| `holonomy_v6` | 1726 | **71.92** | 0/2 | 1.55 | In conclusion, the successful implementation of security audit of internal Docker in a secure environment is one that provides an opportunity to improve security during routine tasks such as data entry, maintenance, and security. |
| `llama_rope` | 1726 | **754.83** | 0/2 | — | weekdays in: The first-3: Initialize data collection month and maintenance round-6 months of 6 months from 4 weeks to reduce-contamazing check-on-9. ⏎  ⏎ weekendpoints, and test cases. During testing, and beyond the project. ⏎ weekendurance Tested with external validation. In- No changes in- The first- Initialize and test data collection month: The first- In... |
| `deltanet_hybrid` | 1726 | **32.31** | 0/2 | — | #!/usr/bin/env python2 ⏎ # -*- coding: utf-8 -*- ⏎ """ ⏎     Copyright (c) 2015-2017 by Houghton Mifflin Company. All rights reserved. ⏎     published by Houghton Mifflin Company. ⏎     :param Houghton Mifflin <email@example.com> ⏎     :param Houghton Mifflin <email@example.com> ⏎  ⏎     This program is free software: you can redistribute it and/or modify ⏎ ... |
| `holonomy_full` | 1726 | **70.95** | 0/2 | 1.67 | This is a test of the security audit methodology. The team was able to identify any errors or issues that might have caused the data loss. They were also able to identify any potential issues with the data or system. This is an important step towards improving security and ensuring the safety of users. |
| `llama_rope` | 1726 | **408.06** | 0/2 | — | OPTests and cluster test results in-updates. ⏎  ⏎  ⏎  ⏎  ⏎ projected to monitor. ⏎  ⏎ test. ⏎  ⏎ test. ⏎  ⏎ test. ⏎  ⏎  ⏎ test. ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎ session. ⏎  ⏎  ⏎  ⏎  ⏎ test. |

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
| `deltanet_hybrid` | 70 | **22.68** | 1/2 | — | 1. The use of solar and wind power reduces the need for electricity to meet the needs of the grid. ⏎ 2. The use of renewable energy sources such as solar, wind, and geothermal power reduce the demand for electricity. ⏎ 3. The use of renewable energy sources such as solar and wind power reduce the need for electricity to meet the needs of the grid. |
| `holonomy_full` | 70 | **21.17** | 1/2 | 1.57 | 1. Renewable energy sources such as solar and wind power generate electricity at a faster rate than traditional electric grid systems. ⏎ 2. Solar and wind power generate more electricity when they are combined, leading to a decrease in greenhouse gas emissions. ⏎ 3. Solar and wind power generate more electricity when they are combined, increasing the overall... |
| `holonomy_v6` | 70 | **27.30** | 1/2 | 1.55 | The paragraph discusses the current state of solar and wind generation in the US, where solar and wind are both major sources of electricity production. The US has a long history of using solar power to generate electricity, but its growth is driven by the need for large-scale solar arrays and solar panels. The US has seen significant growth in solar and win... |
| `llama_rope` | 70 | **23.89** | 1/2 | — | 1. The grid is not in a state of constant growth or decline, so the grid must balance power supply and demand for long term use. ⏎ 2. The grid is not in a state of constant growth or decline, so the grid is not in a state of constant growth or decline. ⏎ 3. The grid is not in a state of constant growth or decline, so it is not in a state of constant growth o... |
| `deltanet_hybrid` | 70 | **13.81** | 1/2 | — | 1. The grid must balance power supply and demand for a long time to meet the demands of daily life. ⏎ 2. The grid must balance power supply and demand for a long time to meet the demands of daily life. ⏎ 3. The grid must balance power supply and demand for a long time to meet the demands of daily life. |
| `holonomy_full` | 70 | **14.20** | 0/2 | 1.66 | 1. Solar and wind generation reduce carbon emissions significantly by absorbing solar energy at night, while they release stored energy during the day. ⏎ 2. Solar and wind generation reduce carbon emissions significantly by absorbing solar energy at night, while they release stored energy during the day. ⏎ 3. Solar and wind generation reduce carbon emissions... |
| `llama_rope` | 70 | **15.24** | 0/2 | — | 1. The use of solar and wind generation reduces the need for fossil fuels by reducing the reliance on fossil fuels. ⏎ 2. The use of renewable energy sources such as solar and wind power reduce carbon emissions significantly, but their output varies with weather. ⏎ 3. The use of solar and wind power reduce the need for fossil fuels by reducing the need for fo... |

### Case `inst_json` — Structured JSON Extraction

- **Instruction**: Extract the person's name, role, and city from the text and output ONLY a valid JSON object with keys `name`, `role`, and `city`.
- **Input**:
```text
Elena Rostova works as a Robotics Engineer based in Zurich.
```
- **Expected Keywords**: `['Elena Rostova', 'Robotics Engineer', 'Zurich', '{']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 55 | **8.81** | 0/4 | — | The data stored in the data is:  ⏎ - Elena - (9 years old) ⏎ - 0.5 year old + 1.0 years old ⏎ - 0.5 year old = 0.5 years ⏎ - 0.5 year old = 0.5 years ⏎ - 0.5 year old = 0.5 years ⏎ - 0.5 year old = 0.5 years ⏎ - 0.5 year old = 0.5 years |
| `holonomy_full` | 55 | **10.78** | 0/4 | 1.35 | ``` ⏎  ⏎ This is an example of a Python program that can be used to create a Python program that can generate a user-friendly, high-level output for a given task. The function will return the name of the person who created the robot and the city it was designed to operate. |
| `holonomy_v6` | 55 | **6.96** | 0/4 | 1.55 | The given input is an example of a user-friendly JSON object that can be used to create a new computer or software application. |
| `llama_rope` | 55 | **11.18** | 0/4 | — | The person is responsible for designing and developing robots that can perform tasks such as building robots, building robots, or performing tasks such as building robots. |
| `deltanet_hybrid` | 55 | **7.05** | 1/4 | — | ``` ⏎ { ⏎   "id": 1, ⏎   "title": "Elenaiora", ⏎   "city": "Berlin" ⏎ } ⏎ ``` |
| `holonomy_full` | 55 | **5.03** | 1/4 | 1.54 | ```python ⏎ my_dict = { ⏎     'Name': 'Elena', ⏎     'Age': [18, 18, 20], ⏎     'City': ['New York', 'Los Angeles', 'Los Angeles', 'Los Angeles'] ⏎ } ⏎ ``` |
| `llama_rope` | 55 | **7.02** | 1/4 | — | { ⏎   "name": "Elena" ⏎ } |

---

## 5. Technical & Scientific Q&A

### Case `qa_ds` — Algorithms: Hash Table vs Binary Search Tree

- **Instruction**: Compare a hash table and a balanced binary search tree in terms of average lookup time complexity and key ordering.
- **Expected Keywords**: `['O(1)', 'O(log']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 25 | **20.62** | 0/2 | — | A balanced binary search tree is a type of binary search tree that uses a combination of the above-defined algorithms to find the most relevant elements in a list. The goal of a balanced binary search tree is to find the most relevant elements in a list, while the goal is to find the most relevant elements in a list that are not in the same order as the prev... |
| `holonomy_full` | 25 | **19.66** | 0/2 | 1.19 | A hash table is a data structure that can be used to store the values of a list or other data. It is often used for indexing, searching, and sorting data. ⏎  ⏎ In this case, the hash table would be: ⏎  ⏎ `table_name` represents the value of the hash table, and `table_name` represents the value of the key-order key. The hash table would have a value of `1` to... |
| `holonomy_v6` | 25 | **31.35** | 0/2 | 1.55 | A hash table is a type of data structure that stores the values of an array or a list of integers, while a balanced binary search tree is a type of data structure that stores values of an array or a list of integers. ⏎  ⏎ In a balanced binary search tree, the value of the array or a list of integers is calculated by dividing the input value by its maximum va... |
| `llama_rope` | 25 | **28.08** | 0/2 | — | A hash table is a type of data structure that stores the value of an item in a list, while a balanced binary search tree is a type of data structure that stores the value of an item in a list. The hash table is used to store the value of an item in a list, while a balanced binary search tree is used to store the value of an item in a list. ⏎  ⏎ A balanced bi... |
| `deltanet_hybrid` | 25 | **30.41** | 0/2 | — | A hash table is a type of data structure that stores the values of a set of characters, such as a string or a list of strings, in a hash table. The key order of the hash table is determined by the length of each character in the hash table, which can be calculated using the following formula: ⏎  ⏎ `hash_table = `[^(i)s - 1]`.` ⏎  ⏎ where `char` represents th... |
| `holonomy_full` | 25 | **19.24** | 0/2 | 1.45 | A balanced binary search tree is a type of tree that has two nodes, each with its own unique value (e.g., the value of "0" or "1". The node with the highest value in the list is considered the "most likely" node). A balanced binary search tree can be used to find the most common values for key-value pairs such as 0 and 1, where each value represents a differ... |
| `llama_rope` | 25 | **18.99** | 0/2 | — | A balanced binary search tree (BST) is a tree-based algorithm that uses the hash function to calculate the maximum number of values in a given range. The BST algorithm has a high degree of complexity, with a large number of nodes and a large number of nodes for each node. ⏎  ⏎ In terms of performance, a balanced binary search tree (BST) is more efficient tha... |

### Case `qa_network` — Systems: TCP Three-Way Handshake

- **Instruction**: Explain the three steps of the TCP three-way handshake clearly and concisely.
- **Expected Keywords**: `['SYN', 'ACK']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 21 | **83.67** | 0/2 | — | The TCP 3-way handshake is a common way for two parties to communicate with one another, using a single, unifying communication method. The first step involves using the third party's communication method, which involves using the third party's communication method, which involves using the third party's communication method, and then using the fourth party'... |
| `holonomy_full` | 21 | **110.01** | 0/2 | 1.30 | The TCP 3-way handshake is a common practice in many industries, where it is used to determine whether an action is necessary or not. Here are some key points: ⏎  ⏎ 1. The first step is to determine if the action is necessary or not: This involves performing a series of tests and procedures that evaluate the situation before making any final decision on whet... |
| `holonomy_v6` | 21 | **140.17** | 0/2 | 1.55 | The TCP 3-way handshake is a two-way handshake, which means that it is done using two or more parties to communicate with each other. The first step in this process is to establish a relationship between the parties involved, where both parties are willing to listen and share information. This can be achieved through the use of protocols such as the TCP 3-wa... |
| `llama_rope` | 21 | **197.22** | 0/2 | — | The three-way handshake is a common phrase used to describe the three-way handshake, which means that it is easy for people to make decisions or make decisions without being explicitly stated. The three-way handshake is often used in business and personal life, where it is used as a way of making decisions or making decisions without being explicitly stated. |
| `deltanet_hybrid` | 21 | **50.17** | 0/2 | — | The TCP three-way handshake is a crucial step in the TCP/IP protocols, where the two parties must work together to achieve a common goal. Here are the three steps: ⏎  ⏎ 1. Identify the purpose and scope of the conversation: The first step in the TCP three-way handshake is to identify the purpose and scope of the conversation. This involves identifying what t... |
| `holonomy_full` | 21 | **79.55** | 0/2 | 1.41 | The TCP 3-way handshake is a crucial step in the TCP/IP protocol suite, which is responsible for ensuring that all communication between two parties is seamless and secure. Here are the steps to follow: ⏎  ⏎ 1. Define the purpose of the handshake: The first step in the TCP/IP protocols is to define what the purpose of the handshake is. This involves defining... |
| `llama_rope` | 21 | **66.92** | 0/2 | — | The three-way handshake is a crucial step in the TCP/IP protocols, as it allows for the exchange of data between two parties. Here are the steps to follow: ⏎  ⏎ 1. Identify the purpose: The first step is to identify the purpose or purpose of the communication. This could be to provide an accurate and reliable response to customers or to ensure that the messa... |

---

## 6. Unsupervised Contradiction / Paradox Curvature Radar (Holonomy Exclusive)

### `paradox_timeline` — Temporal Contradiction Radar (Natural Language)

| Model | Clean $\kappa$ | Paradox $\kappa$ | Curvature $\Delta\%$ | Think (Clean → Paradox) | Paradox Judgment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | — | — | — | — | The passage contains a logical contradiction because it does not contain a logical contradiction between the two statements. The sentence "Dr. Lin" is an example of a logical fallacy in which the speaker uses the word "not" to describe the  |
| `holonomy_full` | 0.30498 | 0.30432 | **-0.2%** | 1.58 → 1.60 | The passage contains an logical contradiction because it does not contain a logicaleffect. The phrase "Dr. Lin's flight to Tokyo" is a logical clause in the sentence, which means that the speaker has already finished their flight and has al |
| `holonomy_v6` | 0.15076 | 0.15817 | **+4.9%** | 1.55 → 1.55 | The passage contains a logical contradiction because it is not an easy read-aloud and does not provide any logical reasons for the passage. The sentence "Dr.Lin" is a logical fallacy because it is not clear whether or not the passage is a l |
| `llama_rope` | — | — | — | — | The passage does not contain a logical fallacy. The passage is a logical fallacy because it uses a logical fallacy to make the statement that the speaker was not actually in Tokyo and that they were not in Tokyo at all. In this case, the sp |
| `deltanet_hybrid` | — | — | — | — | The passage contains a logical contradiction as it does not contain a logical contradiction. The passage is a logical contrast between the two events and it is clear that the passage is not a logical contradiction. It is a logical contrast  |
| `holonomy_full` | 0.29571 | 0.28203 | **-4.6%** | 1.68 → 1.65 | The passage contains an analogy between the passage "Dr. Lin boarded her morning flight to Tokyo on Monday and checked into her hotel that evening" and "Dr.Lin boarded her Tuesday flight to Tokyo on Sunday." The use of the word "on" indicat |
| `llama_rope` | — | — | — | — | The passage does not contain any logical contradiction because it contains a logical contradiction. The passage does not provide a logical contradiction because there is no logical reasoning in the passage. Instead, it provides a logical ar |

### `paradox_code` — Structural Coherence Radar (Python Code)

| Model | Clean $\kappa$ | Paradox $\kappa$ | Curvature $\Delta\%$ | Think (Clean → Paradox) | Paradox Judgment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | — | — | — | — | if (1 < n and (k < 0) <= k: int) -> int: ⏎     print("The given list is not a valid Python function.") ⏎ else: ⏎     print("The given list is not a valid Python function.") |
| `holonomy_full` | 0.08743 | 0.09231 | **+5.6%** | 1.64 → 1.59 | The code is a Python program. It uses the `return` function to calculate the sum of all numbers in an array. The function returns the sum of all numbers in the array. If the value of n is 0, it means that the result is not valid. |
| `holonomy_v6` | 0.06980 | 0.06784 | **-2.8%** | 1.55 → 1.55 | The function `compute_factorial()` is a Python function that returns the sum of all elements in a list. It returns the sum of all elements in the list. The function returns the sum of all elements in the list. |
| `llama_rope` | — | — | — | — | The code is not valid because it is impossible to compute a function without the input and the output. The function can be written as follows: ⏎  ⏎ ```python ⏎ n = int(input('Enter a number: ')) ⏎  ⏎ def compute_factorial(n): ⏎     result = |
| `deltanet_hybrid` | — | — | — | — | import math ⏎ from scipy.optimize import minimize ⏎  ⏎ def test_factorial(n): ⏎     result = 1 ⏎     for k in range(2, n + 1): ⏎         result *= k ⏎     assert result *= k ⏎     return result |
| `holonomy_full` | 0.08687 | 0.08662 | **-0.3%** | 1.78 → 1.71 | This code is a valid and logical way to compute the factorial of an integer. The function takes in two arguments, `n` and `k`. The first argument is `n` which is the value of the variable n that is to be written as the result of the additio |
| `llama_rope` | — | — | — | — | This is a valid Python code. It will return the value of 'n' if `n` is positive and 'k' if not 'k'. If `n` is negative, then `result` is False. |

---

## 7. Zero-CoT Test-Time Latent Compute Scaling (K = 1 vs 3 vs 6)

| Model | Case | K=1 Ref PPL (steps) | K=3 Ref PPL (steps) | K=6 Ref PPL (steps) | K=6 Output Preview |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `holonomy_full` | `code_trace` | 14.36 (0.73) | 12.35 (1.50) | **20.06** (2.04) | The output is: `x = 5` |
| `holonomy_full` | `math_bakery` | 44.01 (0.68) | 39.58 (1.36) | **92.48** (1.87) | The bakery has a total of 24 x 3 = <<24*3=72>>72 croissants ⏎ A store has 72 x 2 = <<72*2=72>>72 croissants ⏎ #### 72 |
| `holonomy_full` | `logic_order` | 268.97 (0.68) | 235.66 (1.34) | **267.87** (1.74) | The longest and tallest are: ⏎ 1. Bob ⏎ 2. Bob ⏎ 3. Bob ⏎ 4. Bob ⏎ 5. Bob ⏎ 6. Bob ⏎ 7. Bob ⏎ 8. Bob ⏎ 9. Bob ⏎ 10. Bob ⏎ 11. Bob ⏎ 12. Bob ⏎ 13. Bob ⏎ 14. Bob ⏎ 15. Bob ⏎ 16. Bob ⏎ 17. Bob ⏎ 18. Bob ⏎ 19. Bob ⏎ 20. Bob  |
| `holonomy_v6` | `code_trace` | 22.31 (1.00) | 21.98 (1.55) | **21.34** (1.95) | x = 5 ⏎ y = 12 ⏎ x = 12 ⏎ y = 12 ⏎  ⏎ # Print the values of x and y ⏎ print(x, y) |
| `holonomy_v6` | `math_bakery` | 36.52 (1.00) | 33.73 (1.55) | **34.51** (1.95) | The bakery makes 24/3=<<24/3=8>>8 croissants per hour. ⏎ So it bakes 8*2=<<8*2=16>>16 croissants in total. ⏎ #### 16 |
| `holonomy_v6` | `logic_order` | 181.03 (1.00) | 169.96 (1.55) | **173.26** (1.95) | Bob is taller than Bob, who is taller than Bob. |
| `holonomy_full` | `code_trace` | 30.50 (0.76) | 31.15 (1.76) | **34.39** (2.44) | #!/usr/bin/env python ⏎  ⏎ import sys, re, os, sys, re, string, sys.stdin, sys.stdout, sys.stderr, sys.stderr, sys.stderr, sys.stderr, sys.stderr, sys.stderr, sys.stderr, sys.stderr, sys.stderr, sys.stderr, sys.st |
| `holonomy_full` | `math_bakery` | 30.18 (0.69) | 29.27 (1.53) | **29.69** (2.10) | The bakery makes 24/3=<<24/3=8>>8 boxes of croissants per hour. ⏎ It bakes 50/100*50=<<50/100*50=25>>25 boxes of croissants per hour. ⏎ So, the total number of boxes is 24+25+25=<<24+25+25=75>>75. ⏎ #### 75 |
| `holonomy_full` | `logic_order` | 109.02 (0.70) | 104.19 (1.50) | **100.36** (1.94) | The shortest and longest are: ⏎ 1. Bob ⏎ 2. Bob ⏎ 3. Bob ⏎ 4. Bob ⏎ 5. David ⏎ 6. David ⏎ 7. David ⏎ 8. David ⏎ 9. David ⏎ 10. David |
