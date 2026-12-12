# Animal-Detector

CS 446 final project: drone photos go to S3, then SQS, then a Lambda container running
[DroneMegaDetector](https://github.com/ConservationDronesAI/DroneMegaDetector). Results are saved
in DynamoDB and people or vehicles trigger an SNS email.

- `cloud/worker/`: Lambda handler, alert rule, Dockerfile
- `experiments/`: test set builder, experiment runner, analysis, raw results

## Setup

1. Build and push the image: `docker build -t worker cloud/worker`, push to an ECR repository.
2. Create a DynamoDB table (partition key `run_id`, sort key `image_key`), an SNS topic with an email subscription, and an SQS queue with a dead-letter queue (max receives 3).
3. Create an S3 bucket that sends `ObjectCreated` events to the queue for the prefixes `runs/` and `demo/`.
4. Create a Lambda function from the image: 3008 MB, 300 s timeout, env vars `TABLE_NAME`, `TOPIC_ARN`, `DETECTION_THRESHOLD=0.3`, `TILED=0`.
5. Add the queue as the function's trigger (batch size 1, max concurrency = the setting under test).
6. Save `experiments/config.json` with `region`, `bucket`, `table`, `function_name`, `mapping_uuid`, `queue_url`, `dlq_url`.

## Run

```
pip install -r experiments/requirements-experiments.txt
python experiments/make_testset.py --source-dir <folder of drone images>
python experiments/run_experiment.py --arms 2,4,8 --runs 5
python experiments/analyze.py experiments/results/<session>
```

Reported results: `experiments/results/20261209-014043/`.
