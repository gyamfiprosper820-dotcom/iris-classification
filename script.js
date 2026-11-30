
let model = null;

const resultBox = document.getElementById("result");
const statusBox = document.getElementById("model-status");
const predictButton = document.getElementById("predict-btn");
const clearButton = document.getElementById("clear-btn");

function showResult(html, isError = false) {
  resultBox.innerHTML = html;
  resultBox.classList.remove("hidden");
  resultBox.classList.toggle("error", isError);
}

function capitalise(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// Load the trained KNN model
async function loadModel() {
  try {
    statusBox.textContent = "Loading classification model...";

    const response = await fetch("model/iris_model.json");

    if (!response.ok) {
      throw new Error("HTTP " + response.status);
    }

    model = await response.json();

    statusBox.textContent = "Classification model loaded successfully.";
    statusBox.classList.remove("error");

    predictButton.disabled = false;

  } catch (error) {

    statusBox.textContent = "Unable to load the classification model.";
    statusBox.classList.add("error");

    showResult(
      "Could not load the model file. Please run the website using a local server and check that model/iris_model.json exists.",
      true
    );

    console.error(error);
  }
}

// Read and validate the four flower measurements
function readInputs() {

  const values = [];

  for (const feature of model.features) {

    const input = document.getElementById(feature);

    const value = parseFloat(input.value);
    const min = parseFloat(input.min);
    const max = parseFloat(input.max);

    if (input.value.trim() === "" || isNaN(value)) {
      throw new Error("Please fill in every measurement.");
    }

    if (value < min || value > max) {
      throw new Error(
        `${feature.replace("_", " ")} should be between ${min} and ${max} cm.`
      );
    }

    values.push(value);
  }

  return values;
}

// K-Nearest Neighbours prediction algorithm
function predictKNN(rawValues) {

  // Standardise input using the training data scaler
  const scaled = rawValues.map(
    (v, i) => (v - model.scaler_mean[i]) / model.scaler_scale[i]
  );

  // Calculate Euclidean distances
  const distances = model.X_train.map((row, index) => {

    let sum = 0;

    for (let i = 0; i < row.length; i++) {
      sum += (row[i] - scaled[i]) ** 2;
    }

    return {
      distance: Math.sqrt(sum),
      label: model.y_train[index]
    };

  });

  // Sort distances from nearest to farthest
  distances.sort((a, b) => a.distance - b.distance);

  // Select the K nearest neighbours
  const neighbours = distances.slice(0, model.k);

  // Count the votes
  const votes = {};

  model.classes.forEach((c) => {
    votes[c] = 0;
  });

  neighbours.forEach((n) => {
    votes[n.label]++;
  });

  // Select the species with the highest votes
  let winner = model.classes[0];

  model.classes.forEach((c) => {
    if (votes[c] > votes[winner]) {
      winner = c;
    }
  });

  return {
    winner,
    votes
  };
}

// Predict button
predictButton.addEventListener("click", () => {

  if (!model) {
    showResult(
      "The model has not loaded yet. Please wait.",
      true
    );
    return;
  }

  try {

    const values = readInputs();

    const { winner, votes } = predictKNN(values);

    const voteText = model.classes
      .map((c) => `${capitalise(c)}: ${votes[c]} of ${model.k}`)
      .join(" | ");

    showResult(
      `<strong>Predicted Species: ${capitalise(winner)}</strong>` +
      `<small>Votes from the ${model.k} nearest flowers:<br>${voteText}</small>`
    );

  } catch (error) {

    showResult(error.message, true);

  }

});

// Clear button
clearButton.addEventListener("click", () => {

  const features = model
    ? model.features
    : [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
      ];

  features.forEach((feature) => {
    document.getElementById(feature).value = "";
  });

  resultBox.classList.add("hidden");
  resultBox.classList.remove("error");

});

// Start loading the model
loadModel();
