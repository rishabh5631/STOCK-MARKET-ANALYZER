const ctx = document.getElementById('chart');

new Chart(ctx, {

type: 'line',

data: {
labels: ["Day1","Day2","Day3","Day4"],
datasets: [{
label: 'Stock Price',
data: [100,105,103,108],
borderWidth: 2
}]
}

});