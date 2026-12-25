# Video walkthrough — narration with screen cues

Two windows side by side, no overlap: Streamlit app on one side, highlights.html on the other.
Record the whole screen. 18 highlight cards.

---

[Highlights: card 1 — "Student Support Prioritizer"]

For my project, I created a Student Support Prioritizer.

I used to be a school psychologist. At the beginning of each year we would meet and get to
know hundreds of new students, and we would always struggle to understand how urgently they
needed help, and whether there were any students at risk.

The only tools we had were questionnaires, and they didn't really solve the problem either.
Students hate doing old-school pen and paper tests, and they're not truthful when they answer.
And these tests create a lot of paperwork and a lot of scoring, which isn't practical for the
counselor either.

So I wanted to create a tool that helps mental health workers in educational settings sort
students, and make sure the ones who actually need the most urgent help get it first.

[Highlights -> Next: "Sort the students — most urgent first"]

In this system every student is still screened, with the same tools and the same seriousness.
The only thing this tool decides is the order.

[Highlights -> Next: "Every student is screened. Only the order changes."]

It works in two stages. First, a pre-screen made up of two standardized tests about stress and
anxiety. Then another stage that looks at where the student stands in relation to depression
and thoughts of self-harm. This is also a standardized test. All of these tests have published
scoring systems.

[Highlights -> Next: "Two stages"]
[App: show the Pre-screen tab, then the PHQ-9 tab — both stages seen before going into either]

---

## STAGE ONE

[Highlights -> Next: "17 questions · stress + anxiety"]
[App: Pre-screen tab, scroll through the questions]

In the pre-screen there are 17 questions. This is the first questionnaire — standardized, with
a published scoring system, asking about stress in the last month. And this is the second one,
also standardized with a published scoring system, asking about worry and tension in the last
two weeks.

[Highlights -> Next: "9 questions · depression + self-harm"]

[Highlights -> Next: "Logistic regression · 2,400 trained · 600 tested"]

I found a survey of almost 3,000 students who answered all the questions in these three tests.
I trained a logistic regression model on almost 2,400 of them, and kept 600 aside to test.

[App: click a Typical wave example to fill in an answer sheet]

Let me show you a typical answer sheet for a hypothetical student.

[Highlights -> Next: "Three waves, ordered by urgency"]

At the end of this stage, students come out in three waves, ordered by urgency. Wave one is
seen first — everything for them needs to be immediate. Students in the later waves are seen
further into the year.

When I looked at the training data, I predicted that 65 percent of wave one, 40 percent of wave
two and 13 percent of wave three would have reported thoughts of self-harm. Then I moved on to
the 600 students my tool had never seen, and the percentages came out 63, 42 and 12 — almost
identical.

[Highlights -> Next: "Wave 1: about 5x more likely"]

Which is to say a student in wave one was about five times more likely to have reported
thoughts of self-harm than a student in wave three.

---

## STAGE TWO

[Highlights -> Next: "Stage 2 — PHQ-9"]
[App: PHQ-9 tab]

In the second stage, the questions focus on depression and self-harm. This is how it looks.

[Highlights -> Next: "Item 9"]
[App: scroll to question 9]

In this questionnaire, item nine is the most important question, because it asks directly about
suicide and self-harm. Here it is.

[App: click Typical level 1, scroll down to the follow-up section]

Let me show you a student who would be in the most urgent level.

[Highlights -> Next: "6 levels"]
[Highlights -> Next: "3 protocols"]
[App: scroll to the bottom, open "The six follow-up levels"]

I grouped the possible outcomes into six levels and three protocols. And I came up with an
escalation rule: any answer above zero on item nine — several days, more than half the days, or
nearly every day — overrides the total score, and the student moves up to immediate safety
follow-up, contacted the same day.

[App: back up to the follow-up block]

Depending on the student's answer and the total score, you can see which protocol the clinician
needs to follow, and where the student stands in terms of urgency. There's also a list of all
the items this student scored high on.

---

## GENERATIVE AI

[App: scroll to "Suggested further reading and resources"]
[Highlights -> Next: "Generative AI"]

Below that I have another section that I built with RAG.

[Highlights -> Next: "20 passages from 6 published sources"]

I took six published sources on suicide prevention and student support and wrote twenty short
passages out of them. The app shows them as they are, with a read-more link.

[Highlights -> Next: "Gemini for the meaning · NumPy for the matching"]

Gemini turns those passages and my protocol steps into numbers that capture their meaning, and
NumPy measures how close they are. That's how my protocols and my resources get matched.

[App: scroll to the Generate summary button and click it]
[Highlights -> Next: "Summary: facts from code, writing from Gemini"]

Because this screen already holds a lot of information, I wanted to make the counselor's life a
bit easier, so I added a Generate summary button here.

The first section starts with the facts, and those come straight from my code — the item nine
answer, the total out of twenty-seven, the level and the protocol. Then Gemini adds a sentence
restating which items the student scored high on. The second section is Gemini summarizing the
sources that will help the counselor with this particular student.

[Highlights -> Next: final card]

And this is how my tool works. Thank you for listening.

---

## SAY IT RIGHT

- "Logistic regression" — not "logistic distribution"
- RAG — three letters. Not "rug", not "rock"
- Survey — not study
- "Several days", "nearly every day" — not "a one", "a three"

## BEFORE RECORDING

- Open the live app a few minutes early so Streamlit is awake
- Test once: click the app, then click Next on the panel — does one click advance it?
- Narration runs about 4.5 minutes without the clicking
