# my training data - small and hand-made by me
# I took some sentence templates and filled different names,
# companies and places in them. total 164 sentences.
# this is NOT a big real dataset like CoNLL-2003, I made it
# only to learn how NER training works.
#
# every sentence is list of (word, tag)
# B-PERSON = first word of person name
# I-PERSON = next word of same name, like Sharma in Rahul Sharma
# O = normal word, not an entity

people = [
    "Rahul Sharma", "Priya Patel", "Amit Kumar", "Sneha Reddy",
    "Arjun Mehta", "Kavya Nair", "Rohan Verma", "Ananya Iyer",
    "Vikram Singh", "Meera Joshi", "Kiran Rao", "Divya Menon",
    "Suresh Gupta", "Pooja Das", "Nikhil Bose", "Ritu Malhotra",
    "Aditya Kulkarni", "Shreya Pillai", "Manish Tiwari", "Neha Kapoor",
]

companies = [
    "Google", "Microsoft", "Amazon", "Infosys", "TCS",
    "Wipro", "Flipkart", "Zomato", "Swiggy", "Adobe",
    "Oracle", "Netflix", "Uber", "Airbnb", "Spotify",
    "HCL Technologies", "Tech Mahindra", "PhonePe", "Razorpay", "CRED",
]

places = [
    "Delhi", "Mumbai", "Bangalore", "Hyderabad", "Chennai",
    "Pune", "Kolkata", "Jaipur", "Lucknow", "Kochi",
    "Ahmedabad", "Indore", "Patna", "Surat", "Nagpur",
    "New Delhi", "San Francisco", "New York", "London", "Singapore",
]


def tag_words(text, label):
    # "Rahul Sharma" -> [("Rahul", "B-PERSON"), ("Sharma", "I-PERSON")]
    words = text.split()
    tagged = [(words[0], "B-" + label)]
    for word in words[1:]:
        tagged.append((word, "I-" + label))
    return tagged


def normal_words(text):
    # normal words get O tag
    return [(word, "O") for word in text.split()]


def make_sentences():
    sentences = []

    for i, person in enumerate(people):
        company = companies[i % len(companies)]
        place = places[i % len(places)]
        other_person = people[(i + 7) % len(people)]
        other_company = companies[(i + 5) % len(companies)]
        other_place = places[(i + 9) % len(places)]

        sentences.append(
            tag_words(person, "PERSON")
            + normal_words("works at")
            + tag_words(company, "ORG")
            + normal_words("in")
            + tag_words(place, "LOC")
            + [(".", "O")]
        )
        sentences.append(
            tag_words(person, "PERSON")
            + normal_words("joined")
            + tag_words(company, "ORG")
            + normal_words("last year")
            + [(".", "O")]
        )
        sentences.append(
            normal_words("the meeting in")
            + tag_words(place, "LOC")
            + normal_words("was attended by")
            + tag_words(person, "PERSON")
            + [(".", "O")]
        )
        sentences.append(
            tag_words(person, "PERSON")
            + normal_words("and")
            + tag_words(other_person, "PERSON")
            + normal_words("visited")
            + tag_words(place, "LOC")
            + normal_words("together")
            + [(".", "O")]
        )
        sentences.append(
            tag_words(company, "ORG")
            + normal_words("opened a new office in")
            + tag_words(place, "LOC")
            + [(".", "O")]
        )
        sentences.append(
            normal_words("students from")
            + tag_words(place, "LOC")
            + normal_words("applied to")
            + tag_words(company, "ORG")
            + normal_words("for internships")
            + [(".", "O")]
        )
        sentences.append(
            tag_words(person, "PERSON")
            + normal_words("moved from")
            + tag_words(place, "LOC")
            + normal_words("to")
            + tag_words(other_place, "LOC")
            + normal_words("for a job at")
            + tag_words(other_company, "ORG")
            + [(".", "O")]
        )
        sentences.append(
            normal_words("my friend")
            + tag_words(person, "PERSON")
            + normal_words("studies in")
            + tag_words(place, "LOC")
            + [(".", "O")]
        )

    # few sentences with no entity at all, otherwise model will
    # try to find name in every sentence
    sentences.append(normal_words("the cat is sitting on the mat ."))
    sentences.append(normal_words("i like to play cricket on sunday ."))
    sentences.append(normal_words("she is reading a book in the library ."))
    sentences.append(normal_words("we should finish the assignment before friday ."))

    return sentences
