pipeline {
    agent {
        docker {
            image 'ium-trainer:1.0'
        }
    }
    options {
        skipDefaultCheckout(true)
    }
    parameters {
        string(
            name: 'SEED',
            defaultValue: '42',
            description: 'SEED do generowania liczb pseudolosowych podczas podziału danych.'
        )
    }
    environment {
        UV_CACHE_DIR = "${WORKSPACE}/.uv-cache"
        DATA_PATH = 'dataset/wine.csv'
        TRAIN_DATA_PATH = 'prepared/train.csv'
        TEST_DATA_PATH = 'prepared/test.csv'
        TEST_SIZE = '0.2'
        MAX_ITER = '1000'
        MODEL_PATH = 'model.pkl'
        METRICS_PATH = 'metrics.json'
        SEED = "${params.SEED}"
    }
    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }
        stage('Lint') {
            steps {
                sh 'uv run ruff format --check .'
                sh 'uv run ruff check .'
            }
        }
        stage('Test') {
            steps {
                sh 'uv run python -m pytest'
            }
        }
        stage('Data prep') {
            steps {
                sh 'uv run python data_prep.py --seed "$SEED"'
            }
        }
        stage('Train') {
            steps {
                sh 'uv run python train.py --seed "$SEED"'
            }
        }
        stage('Evaluate') {
            steps {
                sh 'uv run python evaluate.py --seed "$SEED" --min-accuracy 0.80'
            }
        }
    }
    post {
        success {
            archiveArtifacts artifacts: 'model.pkl, metrics.json'
        }
    }
}
