# Use the specified base image
FROM runpod/pytorch:3.10-1.13.1-116-devel

# Install the model runtime before copying the server source.

RUN echo 'echo "Welcome to DeepFloyd IF runpod!"' >> /root/.bashrc
RUN echo 'echo "To start:"' >> /root/.bashrc
RUN echo 'echo "1. Login to huggingface with \`huggingface-cli login\`."' >> /root/.bashrc
RUN echo 'echo "2. Run \`python3 ./generate.py \"An app logo featuring an apple tree with the words Deep Floyd written underneath\"\`"' >> /root/.bashrc
RUN apt-get install zip -y
RUN pip3 install deepfloyd_if==1.0.2rc0
RUN pip3 install flask xformers==0.0.16
COPY runtime-requirements.txt /tmp/if-runtime-requirements.txt
RUN pip3 install -r /tmp/if-runtime-requirements.txt
RUN pip3 install git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6 --no-deps
RUN pip3 install flask_autoindex
RUN python3 -m pip install pip==26.3 setuptools==84.2.1 wheel==0.48.0

WORKDIR /IF
COPY server.py generate.py LICENSE ./
RUN mkdir /IF/models && mv /root/.cache /IF/models/.cache && ln -sf /IF/models/.cache /root/
RUN mkdir /IF/output

CMD ["python3", "-u", "server.py"]
