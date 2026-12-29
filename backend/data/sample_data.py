"""
Small hand-made training data for the NER model.

I wrote sentence templates and filled them with different names,
companies and places. This is not a big real dataset like CoNLL-2003,
it is only for learning how NER training works.

Each sentence is a list of (word, tag) pairs.
Tags use BIO format:
  B-PERSON = first word of a person name
  I-PERSON = next words of the same person name
  O        = not an entity
"""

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
    """Split an entity like 'Rahul Sharma' into BIO tagged words."""
    words = text.split()
    tagged = [(words[0], "B-" + label)]
    for word in words[1:]:
        tagged.append((word, "I-" + label))
    return tagged


def plain(text):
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
            + plain("works at")
            + tag_words(company, "ORG")
            + plain("in")
            + tag_words(place, "LOC")
            + [(".", "O")]
        )
        sentences.append(
            tag_words(person, "PERSON")
            + plain("joined")
            + tag_words(company, "ORG")
            + plain("last year")
            + [(".", "O")]
        )
        sentences.append(
            plain("the meeting in")
            + tag_words(place, "LOC")
            + plain("was attended by")
            + tag_words(person, "PERSON")
            + [(".", "O")]
        )
        sentences.append(
            tag_words(person, "PERSON")
            + plain("and")
            + tag_words(other_person, "PERSON")
            + plain("visited")
            + tag_words(place, "LOC")
            + plain("together")
            + [(".", "O")]
        )
        sentences.append(
            tag_words(company, "ORG")
            + plain("opened a new office in")
            + tag_words(place, "LOC")
            + [(".", "O")]
        )
        sentences.append(
            plain("students from")
            + tag_words(place, "LOC")
            + plain("applied to")
            + tag_words(company, "ORG")
            + plain("for internships")
            + [(".", "O")]
        )
        sentences.append(
            tag_words(person, "PERSON")
            + plain("moved from")
            + tag_words(place, "LOC")
            + plain("to")
            + tag_words(other_place, "LOC")
            + plain("for a job at")
            + tag_words(other_company, "ORG")
            + [(".", "O")]
        )
        sentences.append(
            plain("my friend")
            + tag_words(person, "PERSON")
            + plain("studies in")
            + tag_words(place, "LOC")
            + [(".", "O")]
        )

    # some sentences with no entity, so model learns normal words also
    sentences.append(plain("the cat is sitting on the mat ."))
    sentences.append(plain("i like to play cricket on sunday ."))
    sentences.append(plain("she is reading a book in the library ."))
    sentences.append(plain("we should finish the assignment before friday ."))

    return sentences
