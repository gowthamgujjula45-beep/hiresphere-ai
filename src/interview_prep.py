
# HIRESPHERE AI - INTERVIEW PREPARATION

INTERVIEW_QUESTIONS = {

    "Python Developer": {
        "Technical": [
            {
                "question": "What is Python?",
                "answer": "Python is a high-level, interpreted programming language used for web development, automation, data science and AI."
            },
            {
                "question": "What is the difference between a list and a tuple?",
                "answer": "A list is mutable, which means we can modify it. A tuple is immutable, which means we cannot modify it after creation."
            },
            {
                "question": "What is a function in Python?",
                "answer": "A function is a reusable block of code that performs a particular task. We define a function using the def keyword."
            },
            {
                "question": "What is OOP?",
                "answer": "Object-Oriented Programming is a programming approach based on classes and objects. Its main concepts include inheritance, encapsulation, polymorphism and abstraction."
            }
        ],
        "HR": [
            {
                "question": "Tell me about yourself.",
                "answer": "I am a Python developer with knowledge of programming fundamentals, SQL and application development. I enjoy learning new technologies and building practical projects."
            },
            {
                "question": "Why should we hire you?",
                "answer": "I am a quick learner with a strong interest in software development. I am willing to improve my technical skills and contribute to the organization."
            }
        ]
    },

    "Data Analyst": {
        "Technical": [
            {
                "question": "What is data analysis?",
                "answer": "Data analysis is the process of collecting, cleaning and examining data to discover useful information and support decisions."
            },
            {
                "question": "What is SQL?",
                "answer": "SQL is a language used to store, retrieve, update and manage data in relational databases."
            },
            {
                "question": "What is data cleaning?",
                "answer": "Data cleaning is the process of correcting missing values, duplicate records and inconsistent data."
            }
        ],
        "HR": [
            {
                "question": "Why do you want to become a Data Analyst?",
                "answer": "I enjoy working with data, finding patterns and converting information into useful insights."
            },
            {
                "question": "How do you handle deadlines?",
                "answer": "I prioritize important tasks, divide work into smaller steps and track my progress."
            }
        ]
    },

    "Machine Learning Engineer": {
        "Technical": [
            {
                "question": "What is Machine Learning?",
                "answer": "Machine Learning is a branch of AI that allows computers to learn patterns from data and make predictions."
            },
            {
                "question": "What is supervised learning?",
                "answer": "Supervised learning trains a model using labeled data, where the correct output is already known."
            },
            {
                "question": "What is overfitting?",
                "answer": "Overfitting happens when a model learns the training data too closely and performs poorly on unseen data."
            },
            {
                "question": "What is the difference between classification and regression?",
                "answer": "Classification predicts categories, while regression predicts continuous numerical values."
            }
        ],
        "HR": [
            {
                "question": "Why are you interested in Machine Learning?",
                "answer": "I am interested in Machine Learning because it helps solve real-world problems using data, algorithms and intelligent systems."
            },
            {
                "question": "Describe a technical project you have worked on.",
                "answer": "Explain the project's objective, technologies used, your contribution, challenges and final result honestly."
            }
        ]
    },

    "Data Scientist": {
        "Technical": [
            {
                "question": "What is Data Science?",
                "answer": "Data Science combines statistics, programming and domain knowledge to extract insights from data."
            },
            {
                "question": "What is NumPy?",
                "answer": "NumPy is a Python library used for numerical computing and working with multidimensional arrays."
            },
            {
                "question": "What is Pandas?",
                "answer": "Pandas is a Python library used for data manipulation and analysis."
            }
        ],
        "HR": [
            {
                "question": "Why do you want to become a Data Scientist?",
                "answer": "I enjoy analyzing information, solving problems and using data to support better decisions."
            },
            {
                "question": "How do you approach a difficult problem?",
                "answer": "I understand the problem, divide it into smaller parts, explore possible solutions and test the results."
            }
        ]
    },

    "Accountant": {
        "Technical": [
            {
                "question": "What is accounting?",
                "answer": "Accounting is the process of recording, classifying and summarizing financial transactions."
            },
            {
                "question": "What is a balance sheet?",
                "answer": "A balance sheet is a financial statement that shows assets, liabilities and owner's equity at a particular date."
            },
            {
                "question": "What is a journal entry?",
                "answer": "A journal entry is the initial record of a financial transaction using debit and credit accounts."
            }
        ],
        "HR": [
            {
                "question": "Why did you choose accounting?",
                "answer": "I am interested in financial records, calculations and maintaining accurate financial information."
            },
            {
                "question": "How do you avoid mistakes in financial records?",
                "answer": "I carefully verify transactions, maintain proper documentation and regularly reconcile records."
            }
        ]
    }
}


def display_questions(role, category):

    questions = INTERVIEW_QUESTIONS[role][category]

    print("\n======================================")
    print("       HIRESPHERE AI")
    print("      INTERVIEW PREPARATION")
    print("======================================")

    print("\nTarget Role:", role)
    print("Question Category:", category)

    for index, item in enumerate(questions, start=1):

        print(f"\nQUESTION {index}:")
        print(item["question"])

        print("\nSUGGESTED ANSWER:")
        print(item["answer"])

        print("-" * 40)

    print("\nInterview preparation completed!")


if __name__ == "__main__":

    print("\nHIRESPhERE AI - INTERVIEW PREPARATION")

    roles = list(INTERVIEW_QUESTIONS.keys())

    print("\nAvailable Job Roles:")

    for index, role in enumerate(roles, start=1):
        print(f"{index}. {role}")

    try:

        role_choice = int(input("\nSelect your job role: "))

        if role_choice < 1 or role_choice > len(roles):
            raise ValueError("Invalid job role selection.")

        selected_role = roles[role_choice - 1]

        print("\nQuestion Categories:")
        print("1. Technical Questions")
        print("2. HR Questions")
        print("3. Both")

        category_choice = int(input("\nSelect category: "))

        if category_choice == 1:
            display_questions(selected_role, "Technical")

        elif category_choice == 2:
            display_questions(selected_role, "HR")

        elif category_choice == 3:
            display_questions(selected_role, "Technical")
            display_questions(selected_role, "HR")

        else:
            raise ValueError("Invalid category selection.")

    except ValueError as error:
        print("\nError:", error)
