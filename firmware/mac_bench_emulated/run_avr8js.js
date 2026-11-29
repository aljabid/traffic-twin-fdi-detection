const fs = require('fs');
const { CPU, avrInstruction, AVRIOPort, portBConfig } = require('avr8js');

function loadHex(path, bytes) {
  const out = new Uint8Array(bytes);
  let base = 0;
  for (const line of fs.readFileSync(path, 'utf8').split(/\r?\n/)) {
    if (!line.startsWith(':')) continue;
    const n = parseInt(line.substr(1, 2), 16);
    const addr = parseInt(line.substr(3, 4), 16);
    const type = parseInt(line.substr(7, 2), 16);
    if (type === 0) for (let i = 0; i < n; i++) out[base + addr + i] = parseInt(line.substr(9 + 2 * i, 2), 16);
    else if (type === 2) base = parseInt(line.substr(9, 4), 16) << 4;
    else if (type === 4) base = parseInt(line.substr(9, 4), 16) << 16;
  }
  return new Uint16Array(out.buffer);
}

const [hexPath, runsArg] = process.argv.slice(2);
const runs = Number(runsArg || 50);
const program = loadHex(hexPath, 0x40000);
const cpu = new CPU(program, 0x2100);
const portB = new AVRIOPort(cpu, portBConfig);
let current = 0, start = 0, done = false;
const results = {};
portB.addListener((value) => {
  if (value === 0xff) { done = true; return; }
  if (value !== 0 && current === 0) { current = value; start = cpu.cycles; }
  else if (value === 0 && current !== 0) { results[current] = cpu.cycles - start; current = 0; }
});
const limit = 16e6 * 600;
while (!done && cpu.cycles < limit) { avrInstruction(cpu); cpu.tick(); }
for (const [id, cycles] of Object.entries(results)) {
  const per = cycles / runs;
  console.log(JSON.stringify({ op: Number(id), runs, cycles_per_op: Math.round(per), ms_at_16MHz: +(per / 16000).toFixed(3) }));
}
if (!done) console.log('did not finish');
