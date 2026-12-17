1. Initial Setup and Organizations
   After choosing the topic on German legal domain, we had the complication of selection the way in which we can go to build the reproducible pipeline. As the German legal text is linguistically very complex as like other complex structured language so we had to take some preparations to find the way. Then we wanted to translate our practical working flow from the research problem. Our objective was to setup the reproducible experiment of text detection for human-written and AI-written text for German legal domain. We didn't only focus on only making the classifier but thought beyond that. Preparing the dataset, creating AI-generated data, pre-processing, model-training, and evalulation which will work as connected pipeline because if there is any change happens to generate the dataset or changing the pre-processing which causes the changing in result of detection.

We have structed an end-to-end pipeline:

- Legal human data collection
- Generating AI data
- Preprocessing
- Model training and
- Inference
  First step was to collect authentic or human-written German legal text as many as we can. So, from 7 different sources we have collected 17 GB raw text and then generated AI data like 346K using 8 LLMs. After that we had to go through the pre-processing using spaCy + dedup to keep the same structure in both the dataset. Then we have decided that we may need to approach with different models for the detection and need to keep separate the training and testing data. Afterwards, need to evaluate different matric on the performance of trained detector. The goal of this structure was that each and every stage can be change separately and examine.

We have divided the project into multiple logical components such as Data mining, AI-generation, pre-processing, models, training and evaluation, and inference. As a result, the code of data collection and model-training never coupled tightly. This also helps to make easier to work with new model or dataset in future. Our main goal is reproducibility so it was important to have a clear separation in different stages of the project.

Before start working on the project, we planned for how we can store the collected data and generated content. As we are working for German legal text in this project and planned to prepare the training and testing dataset later so it was our strategy to keep separate the raw data, generated data, and processed data in the project directory.

- data/mine/: This directory was used to store human written dataset from the different sources which helped to understand from exactly which resources being used for Data Mining and can process or update the data for the specified source easily.
- data/generate/: This directory was used to store the AI generated texts that are prepared by different models and generation settings like temperature so that we can analzse the output easily.
- data/process/: To store the process data for training and testing after pre-processing we have used this directory. As we kept raw and process data separately it helps in reusing the raw data if there is any change comes in preprocessing.

Besides that, we kept the separate folders model check points and fined trained models which created during training. We used SQLite database from MLflow to track the evaluation mertric and experiment's result. It clearly defines our goal that from the beginning we always prepared for the well sturtured of data, models, experiment's result and manage them easily as the project grows.

As mentioned earlier, reproducibility was always our concern from the beginning and that's why we thought to define some parameters centrally. For example, we have used fixed random speed for data processing and splitting the dataset. In this project, RANDOM_SEED=42 and 10% splitting for training-set being used so that if needed to run the experiment again can keep the behaviour consistent for random operations. Alongside, config.py is used to easily change the experiment settings and works well to reproduce.

4. Writing Documentation

From the beginning of our project, we tried to documented every small thing that can be useful to track our work and lastly can help to write the report. We did several online meetings and distributed our work. For example, after the data mining part, we recorded all the sources and their specific mining modules so that we can review easily later. We used github for the virtual platform to evalute our works and share between the team members and this process helped us to balance a good workflow. Also, before writing the final report, we made a table of content (TOC) to make sure nothing can skipped during report writing and used github to keep record on our work.
