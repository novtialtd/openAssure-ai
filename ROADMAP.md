# OpenAssure AI roadmap

Our goal is to help people explain a model decision and check how much confidence
to place in the explanation. This roadmap describes priorities for the open-source
library and local Studio. The linked issues track the work. Priorities can change
as contributors share examples and test results.

## Current priorities

| Goal | Work you can pick up |
| --- | --- |
| Help readers interpret an explanation | [Explain target and limit](https://github.com/novtialtd/openAssure-ai/issues/4) and [show the table behind a plot](https://github.com/novtialtd/openAssure-ai/issues/5). |
| Make reports and text results dependable | Test [invalid report sections](https://github.com/novtialtd/openAssure-ai/issues/6) and [repeated words](https://github.com/novtialtd/openAssure-ai/issues/7). |
| Make Studio's defaults explicit | Check [saved work when storage is off](https://github.com/novtialtd/openAssure-ai/issues/8) and [group metrics when a rate is undefined](https://github.com/novtialtd/openAssure-ai/issues/10). |
| Show how more classifiers behave | Add an [offline multiclass SVC example](https://github.com/novtialtd/openAssure-ai/issues/9) that explains how to interpret the scores. |

## What we want to learn next

- Which supported model and data combinations are hard to explain? A small example
  with public or synthetic data helps us reproduce the problem and add a regression test.
- When do the [validation results](VALIDATION.md) carry over to different populations?
  Proposals should identify the data, comparison method and success criteria before a run.
- Where do people get stuck reviewing decisions in Studio? We welcome reports about
  keyboard navigation, small screens and unclear explanations, with steps to reproduce.

## Get involved

Choose an [open first issue](https://github.com/novtialtd/openAssure-ai/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22)
and follow the [contributor guide](CONTRIBUTING.md). For a larger idea,
[open a feature request](https://github.com/novtialtd/openAssure-ai/issues/new?template=feature_request.md)
so we can discuss the use case and how to test it before implementation.
