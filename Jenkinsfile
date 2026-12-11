pipeline {
    agent {
        docker {
            image 'ium-trainer:1.0'
        }
    }
    options {
        skipDefaultCheckout(true)
    }
    environment {
        UV_CACHE_DIR = "${WORKSPACE}/.uv-cache"
        DATA_PATH = 'dataset/wine.csv'
        SEED = '42'
    }
    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }
        stage('Build') {
            steps {
                sh '''
                    if [ ! -x .venv/bin/python ]; then
                        uv venv --clear .venv
                    fi
                    uv pip install --python .venv/bin/python -r requirements.txt
                '''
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
        stage('Train') {
            environment {
                TEST_SIZE = '0.2'
                MAX_ITER = '1000'
                MODEL_PATH = 'model.pkl'
            }
            steps {
                sh 'uv run python train.py'
            }
        }
    }
    post {
        success {
            archiveArtifacts artifacts: 'model.pkl'
        }
    }
}
